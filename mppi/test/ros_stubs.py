"""Small message/Node doubles for offline callback tests; not a ROS emulator."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch


class Point:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z


class Quaternion:
    def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
        self.x, self.y, self.z, self.w = x, y, z, w


class Pose:
    def __init__(self):
        self.position, self.orientation = Point(), Quaternion()


def header():
    return NS(stamp=NS(sec=0, nanosec=0), frame_id='')


class PoseStamped:
    def __init__(self):
        self.header, self.pose = header(), Pose()


class PoseArray:
    def __init__(self):
        self.header, self.poses = header(), []


class PathMsg(PoseArray):
    pass


class Odometry:
    def __init__(self):
        self.header, self.child_frame_id = header(), ''
        self.pose = NS(pose=Pose())
        self.twist = NS(twist=NS(linear=Point(), angular=Point()))


class Marker:
    DELETEALL, ADD, ARROW, SPHERE_LIST, LINE_STRIP, TEXT_VIEW_FACING = range(6)

    def __init__(self, **kwargs):
        self.header, self.pose, self.scale = header(), Pose(), Point()
        self.color = NS(r=0.0, g=0.0, b=0.0, a=0.0)
        self.points = []
        self.__dict__.update(kwargs)


class MarkerArray:
    def __init__(self):
        self.markers = []


class Time:
    def __init__(self, nanoseconds=0, **kwargs):
        self.nanoseconds = nanoseconds

    def to_msg(self):
        sec, nanosec = divmod(self.nanoseconds, 1_000_000_000)
        return NS(sec=int(sec), nanosec=int(nanosec))


class Publisher:
    def __init__(self, message_type, topic):
        self.message_type, self.topic, self.messages = message_type, topic, []

    def publish(self, message):
        assert isinstance(message, self.message_type)
        self.messages.append(deepcopy(message))


class Node:
    overrides = {}

    def __init__(self, name):
        self.name, self.parameters, self.publishers = name, {}, {}
        self.now_seconds = 10.0

    def declare_parameter(self, name, value):
        self.parameters[name] = NS(value=self.overrides.get(name, value))
        return self.parameters[name]

    def get_parameter(self, name):
        return self.parameters[name]

    def has_parameter(self, name):
        return name in self.parameters

    def create_publisher(self, message_type, topic, qos):
        pub = Publisher(message_type, topic)
        self.publishers[topic] = pub
        return pub

    def create_subscription(self, *args):
        return NS()

    def create_timer(self, *args, **kwargs):
        return NS()

    def get_logger(self):
        ignore = lambda *args, **kwargs: None
        return NS(info=ignore, warning=ignore, error=ignore)

    def get_clock(self):
        return NS(now=lambda: Time(round(self.now_seconds * 1e9)))


def load_ros_script(name):
    """Import the real adapter with only its ROS dependencies substituted."""
    modules = {}

    def module(name, **values):
        result = ModuleType(name)
        result.__dict__.update(values)
        modules[name] = result

    module('rclpy')
    module('rclpy.node', Node=Node)
    module('rclpy.time', Time=Time)
    module('rclpy.duration', Duration=lambda **kwargs: NS())
    module('rclpy.clock', Clock=lambda **kwargs: NS(), ClockType=NS(STEADY_TIME=1))
    module('rclpy.executors', MultiThreadedExecutor=object)
    module('rclpy.qos', QoSProfile=lambda **kwargs: NS(),
           ReliabilityPolicy=NS(BEST_EFFORT=1, RELIABLE=2),
           DurabilityPolicy=NS(TRANSIENT_LOCAL=1), HistoryPolicy=NS(KEEP_LAST=1))
    module('ament_index_python')
    module('ament_index_python.packages', get_package_share_directory=lambda name: '/unused')
    module('geometry_msgs')
    module('geometry_msgs.msg', Point=Point, Quaternion=Quaternion, Pose=Pose,
           PoseStamped=PoseStamped, PoseArray=PoseArray)
    module('nav_msgs')
    module('nav_msgs.msg', Odometry=Odometry, Path=PathMsg, OccupancyGrid=object)
    module('sensor_msgs')
    module('sensor_msgs.msg', LaserScan=object)
    module('std_msgs')
    module('std_msgs.msg', Float32MultiArray=NS)
    module('visualization_msgs')
    module('visualization_msgs.msg', Marker=Marker, MarkerArray=MarkerArray)
    module('tf2_ros', Buffer=lambda: NS(), TransformListener=lambda *args: NS(),
           TransformException=RuntimeError)
    path = Path(__file__).resolve().parents[1] / 'scripts' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {**modules, name: result}):
        spec.loader.exec_module(result)
    return result
