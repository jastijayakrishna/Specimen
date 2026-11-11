"""Read each job's robot (link masses, inertias, joint frames) from the simulator once.

Writes catch/sense/models/<robot>.json and job_robots.json. Run again after changing the pins.
"""
import json

from catch.sense.model import JOB_ROBOTS, MODEL_DIR, ArmModel
from catch.sim import make_env
from catch.world import JOBS


def main():
    robots, saved = {}, {}
    for job in JOBS:
        env = make_env(job, control_mode=None)
        env.reset(seed=0)
        uid = env.unwrapped.agent.uid
        robots[job] = uid
        if uid not in saved:
            model = ArmModel.from_sim(env)
            model.save(uid)
            saved[uid] = model
            print(f"{uid}: {len(model.names)} links, {model.mass.sum():.3f} kg, tcp link index {model.tcp}")
        env.close()
    MODEL_DIR.mkdir(exist_ok=True)
    JOB_ROBOTS.write_text(json.dumps(robots, indent=1), encoding="utf-8")
    print(robots)


if __name__ == "__main__":
    main()
