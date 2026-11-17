"""Rigid-body model of the Franka FR3 that recorded REASSEMBLE, with gravity.

Link masses, centres of mass, inertias and joint frames are Franka's published values, from
github.com/frankarobotics/franka_description at commit 7aeeddc449edf8d62b594f9e36a81da53e7796f9:
robots/fr3/inertials.yaml, robots/fr3/kinematics.yaml and end_effectors/franka_hand/inertials.yaml.
A force sensor and two mounting plates sit between flange and hand, and a camera rides on the hand
(github.com/TUWIEN-ASL/REASSEMBLE at commit 432cc15ce3e028edc2f98a786f28bf6baf31ac6f,
reassemble_description/robots/common/franka_robot_FT.xacro). Their masses are published nowhere, so
they enter as one point mass in the flange frame that has to be fitted from the recordings.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from catch.sense.model import N_ARM, ArmModel

GRAVITY = 9.81
HALF = np.pi / 2
# Where each joint sits in the link before it: x, y, z, roll. Each turns about its own z.
JOINTS = ((0, 0, 0.333, 0), (0, 0, 0, -HALF), (0, -0.316, 0, HALF), (0.0825, 0, 0, HALF),
          (-0.0825, 0.384, 0, -HALF), (0, 0, 0, HALF), (0.088, 0, 0, HALF))
# Links 0 to 7: mass, centre of mass, inertia about it (xx, xy, xz, yy, yz, zz), all in the link frame.
LINKS = (
    (2.3966, (-0.0172, 0.0004, 0.0745), (0.009, 0.0, 0.002, 0.0115, 0.0, 0.0085)),
    (2.9274653454, (0.0000004128, -0.0181251324, -0.0386035970),
     (0.023927316485107913, 1.3317903455714081e-05, -0.00011404774918616684,
      0.0224821613275756, -0.0019950320628240115, 0.006350098258530016)),
    (2.9355370338, (0.0031828864, -0.0743221644, 0.0088146084),
     (0.041938946257609425, 0.00020257331521090626, 0.004077784227179924,
      0.02514514885014724, -0.0042252158006570156, 0.06170214472888839)),
    (2.2449013699, (0.0407015686, -0.0048200565, -0.0289730823),
     (0.02410142547240885, 0.002404694559042109, -0.002856269270114313,
      0.01974053266708178, -0.002104212683891874, 0.019044494482244823)),
    (2.6155955791, (-0.0459100965, 0.0630492960, -0.0085187868),
     (0.03452998321913202, 0.01322552265982813, 0.01015142998484113,
      0.028881621933049058, -0.0009762833870704552, 0.04125471171146641)),
    (2.3271207594, (-0.0016039605, 0.0292536262, -0.0972965990),
     (0.051610278463662895, -0.005715173387783472, -0.0035673167625872135,
      0.04787729713371481, 0.010673985108535986, 0.016423625579357254)),
    (1.8170376524, (0.0597131221, -0.0410294666, -0.0101692726),
     (0.005412333594383447, 0.006193456360285834, 0.0014219289306117652,
      0.014058329545509979, -0.0013140753741120031, 0.016080817924212554)),
    (0.6271432862, (0.0045225817, 0.0086261921, -0.0161633251),
     (0.00021092389150104718, -2.433299114461931e-05, 4.564480393778983e-05,
      0.00017718568002411474, 8.744070223226438e-05, 5.993190599659971e-05)),
)
# The hand, with its two 0.0291 kg fingers counted at the hand's centre of mass.
HAND = (0.6544 + 2 * 0.0291, (-0.0000376, 0.0119128, 0.0207260), (0.00186, 0.0, 0.0, 0.0003, -0.00002, 0.00174))
FLANGE_Z = 0.107        # link 7 to the flange
TCP_Z = 0.1034          # hand to the point between the fingertips
HAND_Z = 0.174 - TCP_Z  # flange to hand: the recorded hand pose is 0.174 m and -45 degrees from the flange (NOTES.md)
HAND_YAW = -np.pi / 4
Z_TO_X = np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])      # ArmModel joints turn about their x


class GravityArmModel(ArmModel):
    """An ArmModel under gravity along the base's -z.

    rnea gains the torque that holds the arm up. The momentum observer takes its Coriolis term from
    rnea, so it then subtracts gravity with no change to its code. mass_times stays free of gravity.
    """

    def gravity_torque(self, q):
        """Joint torques (T, 7) that hold the arm still at q."""
        fk = self.fk(q)
        tau = np.zeros((np.asarray(q).shape[0], N_ARM))
        for i, mass in enumerate(self.mass):
            com = fk["pos"][i] + fk["rot"][i] @ self.com[i]
            j = i
            while self.parent[j] >= 0:
                if self.jtype[j] == "revolute":
                    tau[:, self.qidx[j]] += mass * GRAVITY * np.cross(fk["axis"][j], com - fk["origin"][j])[:, 2]
                j = self.parent[j]
        return tau

    def rnea(self, q, qd, qdd):
        """Joint torques (T, 7) that produce accelerations qdd at state (q, qd) under gravity."""
        return super().rnea(q, qd, qdd) + self.gravity_torque(q)

    def mass_times(self, q, v):
        """M(q) @ v, shape (T, 7)."""
        v = np.asarray(v, dtype=float)
        return super().rnea(q, np.zeros_like(v), v)


def fr3(tool_mass=0.0, tool_com=(0.0, 0.0, 0.0)) -> GravityArmModel:
    """The arm and hand, plus a point mass at tool_com in the flange frame for whatever else it carries."""
    eye, nothing = np.eye(3), (0.0,) * 6
    rows = [("fr3_link0", -1, "fixed", -1, (0, 0, 0), eye, eye, *LINKS[0])]
    for j, (x, y, z, roll) in enumerate(JOINTS):
        turned = Rotation.from_euler("x", roll).as_matrix() @ Z_TO_X
        rows.append((f"fr3_link{j + 1}", j, "revolute", j, (x, y, z), turned, Z_TO_X, *LINKS[j + 1]))
    rows += [
        ("fr3_tool", 7, "fixed", -1, (0, 0, FLANGE_Z), eye, eye, tool_mass, tool_com, nothing),
        ("fr3_hand", 7, "fixed", -1, (0, 0, FLANGE_Z + HAND_Z), Rotation.from_euler("z", HAND_YAW).as_matrix(), eye, *HAND),
        ("fr3_hand_tcp", 9, "fixed", -1, (0, 0, TCP_Z), eye, eye, 0.0, (0, 0, 0), nothing),
    ]
    names, parent, jtype, qidx, p_pj, R_pj, R_cj, mass, com, inertia = zip(*rows)
    return GravityArmModel({
        "names": names, "parent": parent, "jtype": jtype, "qidx": qidx, "p_pj": p_pj, "R_pj": R_pj,
        "p_cj": np.zeros((len(rows), 3)), "R_cj": R_cj, "mass": mass, "com": com,
        "inertia": [[[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]] for xx, xy, xz, yy, yz, zz in inertia]})
