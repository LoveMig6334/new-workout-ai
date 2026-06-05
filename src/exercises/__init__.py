"""Exercise registry. Each submodule registers its exercises here."""

from exercises.back_hand_stretch import BackHandStretchLeft, BackHandStretchRight
from exercises.base import Exercise
from exercises.chest_shoulder_stretch import ChestShoulderStretch
from exercises.front_hand_stretch import FrontHandStretchLeft, FrontHandStretchRight
from exercises.neck_flexion_stretch import NeckFlexionStretch
from exercises.neck_stretch import NeckStretchLeft, NeckStretchRight
from exercises.shoulder_stretch import ShoulderStretchLeft, ShoulderStretchRight


EXERCISES: dict[str, Exercise] = {
    "neck_stretch_left": NeckStretchLeft(),
    "neck_stretch_right": NeckStretchRight(),
    "shoulder_stretch_left": ShoulderStretchLeft(),
    "shoulder_stretch_right": ShoulderStretchRight(),
    "chest_shoulder_stretch": ChestShoulderStretch(),
    "front_hand_stretch_left": FrontHandStretchLeft(),
    "front_hand_stretch_right": FrontHandStretchRight(),
    "back_hand_stretch_left": BackHandStretchLeft(),
    "back_hand_stretch_right": BackHandStretchRight(),
    "neck_flexion_stretch": NeckFlexionStretch(),
}
