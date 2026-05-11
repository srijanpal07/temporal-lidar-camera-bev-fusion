NUSCENES_DETECTION_CLASSES = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
]


CATEGORY_TO_DETECTION_CLASS = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.emergency.ambulance": "truck",
    "vehicle.emergency.police": "truck",
    "vehicle.construction": "construction_vehicle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.trailer": "trailer",
    "movable_object.barrier": "barrier",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.personal_mobility": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.stroller": "pedestrian",
    "human.pedestrian.wheelchair": "pedestrian",
    "movable_object.trafficcone": "traffic_cone",
}


def category_to_detection_class(category_name):
    return CATEGORY_TO_DETECTION_CLASS.get(category_name)


def detection_categories(class_names=None):
    class_names = set(class_names or NUSCENES_DETECTION_CLASSES)
    return {
        category_name
        for category_name, detection_class in CATEGORY_TO_DETECTION_CLASS.items()
        if detection_class in class_names
    }
