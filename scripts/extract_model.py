"""Read the Panda's link masses, inertias and joint frames from the simulator once."""
from catch.sense.model import ArmModel, DEFAULT_PATH
from catch.sim import make_env

env = make_env("PickCube-v1")
env.reset(seed=0)
model = ArmModel.from_sim(env)
model.save()
print("saved", DEFAULT_PATH, "links:", len(model.names), "total mass: %.3f kg" % model.mass.sum())
print(list(zip(model.names, model.jtype, model.qidx.tolist())))
