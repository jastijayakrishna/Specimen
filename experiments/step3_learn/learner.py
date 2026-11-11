"""Phase 3, self-practice: from its own retries the robot learns which fix suits which failure, and never stops.

Phase 2 allows one fix per run, so each alarm is one decision with one outcome. Two things learn from it:
- Table: per (failure name, fix) a Beta posterior over the success rate, from Beta(1, 1).
  In practice it tries fixes by Thompson sampling (draw a rate from each posterior, try the highest), so a fix
  that has shown itself worse is soon left alone. On duty, list "carry on" first: another fix counts only when
  it beats the first with 95% probability, so a name never practised does nothing; among the fixes that count
  it uses the one whose rate is highest at the posterior's 5th percentile.
- Ensemble: five small networks that read what the robot felt and commanded just before the alarm and predict
  the chance that each fix works. A fix is worth what the most pessimistic network says.
Learner joins them. Every fifth decision goes to a protected memory that no network trains on. Every 50
decisions new networks are trained; they replace the old ones only if they predict the protected memory at
least as well, and they are trusted only while they predict it better than a table does. Trusted networks
decide on duty (among the fixes that count in the table), and in practice they spare the robot the tries
they can already see will fail.
"""
import numpy as np
import torch
from scipy.stats import beta
from torch import nn

COPIES, STEPS, EDGE = 5, 300, 3.0     # inputs beyond EDGE standard deviations of practice count as the edge
PROTECT_EVERY, REFIT_EVERY, HOPELESS = 5, 50, 0.05


def log_loss(chance, ok):
    chance = np.clip(chance, 1e-6, 1 - 1e-6)
    return float(-np.mean(np.where(ok, np.log(chance), np.log(1 - chance))))


class Table:
    def __init__(self, fixes):
        self.fixes, self.counts = tuple(fixes), {}      # counts[name][fix] = [successes, failures]

    def learn(self, name, fix, ok):
        self.counts.setdefault(name, np.zeros((len(self.fixes), 2)))[self.fixes.index(fix), 0 if ok else 1] += 1

    def posterior(self, name):
        return (self.counts.get(name, np.zeros((len(self.fixes), 2))) + 1).T

    def explore(self, name, rng) -> str:
        return self.fixes[int(np.argmax(rng.beta(*self.posterior(name))))]

    def lower(self, name):
        """5th percentile of each fix's success rate; -1 for a fix that does not count."""
        a, b = self.posterior(name)
        p = np.linspace(0, 1, 2001)[:, None]
        first = beta.cdf(p, a[0], b[0])
        better = (np.diff(beta.cdf(p, a, b), axis=0) * (first[1:] + first[:-1]) / 2).sum(axis=0)
        better[0] = 1.0
        return np.where(better >= 0.95, beta.ppf(0.05, a, b), -1.0)

    def best(self, name) -> str:
        return self.fixes[int(np.argmax(self.lower(name)))]


class Ensemble:
    def __init__(self, n_fixes, seed=0):
        self.n_fixes, self.seed = n_fixes, seed

    def fit(self, x, fix, ok):
        """x: (decisions, inputs) what the robot felt and commanded; fix: index of the fix tried; ok: did it work."""
        torch.set_num_threads(1)                        # the same numbers on every run (amendment A22)
        x, fix, ok = np.asarray(x, dtype=np.float32), np.asarray(fix), np.asarray(ok, dtype=np.float32)
        self.mean, self.scale = x.mean(axis=0), x.std(axis=0) + 1e-6
        self.nets = []
        for copy in range(COPIES):
            torch.manual_seed(self.seed + copy)
            net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, self.n_fixes))
            rows = torch.randint(len(x), (len(x),))     # each copy practises on its own resample
            xs, taken, y = self._inputs(x)[rows], torch.as_tensor(fix)[rows, None], torch.as_tensor(ok)[rows]
            opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
            for _ in range(STEPS):
                opt.zero_grad()
                nn.functional.binary_cross_entropy_with_logits(net(xs).gather(1, taken)[:, 0], y).backward()
                opt.step()
            self.nets.append(net.eval())
        return self

    def _inputs(self, x):
        return torch.as_tensor(np.clip((np.asarray(x, dtype=np.float32) - self.mean) / self.scale, -EDGE, EDGE))

    def chances(self, x):
        """Each copy's chance that each fix works: (copies, ..., fixes)."""
        torch.set_num_threads(1)
        with torch.no_grad():
            return torch.sigmoid(torch.stack([net(self._inputs(x)) for net in self.nets])).numpy()

    def value(self, x):
        return self.chances(x).min(axis=0)


class Learner:
    def __init__(self, fixes):
        self.table, self.net, self.trusted, self.memory = Table(fixes), None, False, []

    def learn(self, name, x, fix, ok):
        self.table.learn(name, fix, ok)
        self.memory.append((name, np.asarray(x, dtype=np.float32), self.table.fixes.index(fix), bool(ok)))
        if len(self.memory) % REFIT_EVERY == 0:
            self._refit()

    def _refit(self):
        protected = np.arange(len(self.memory)) % PROTECT_EVERY == PROTECT_EVERY - 1
        names, x, fix, ok = (np.array(column) for column in zip(*self.memory))
        new = Ensemble(len(self.table.fixes)).fit(x[~protected], fix[~protected], ok[~protected])
        table = Table(self.table.fixes)
        for i in np.flatnonzero(~protected):
            table.learn(names[i], table.fixes[fix[i]], ok[i])
        px, pfix, pok = x[protected], fix[protected], ok[protected]

        def loss(net):
            return log_loss(net.chances(px).mean(axis=0)[np.arange(len(pfix)), pfix], pok)
        if self.net is None or loss(new) <= loss(self.net):
            self.net = new
        by_table = [a[f] / (a[f] + b[f]) for (a, b), f in zip(map(table.posterior, names[protected]), pfix)]
        self.trusted = loss(self.net) < log_loss(np.array(by_table), pok)

    def explore(self, name, x, rng) -> str:
        """Practice: Thompson sampling, minus the fixes that even the most hopeful network gives under 5% here."""
        draw = rng.beta(*self.table.posterior(name))
        if self.trusted:
            draw[self.net.chances(x).max(axis=0) < HOPELESS] = -1.0
        return self.table.fixes[int(np.argmax(draw))]

    def best(self, name, x) -> str:
        """Duty: the table's choice, or the networks' among the fixes that count in the table."""
        if not self.trusted:
            return self.table.best(name)
        value = self.net.value(x)
        return self.table.fixes[max(np.flatnonzero(self.table.lower(name) >= 0), key=value.__getitem__)]
