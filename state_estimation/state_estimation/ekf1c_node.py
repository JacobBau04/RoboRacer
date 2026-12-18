"""ekf1c: estimator 1C on the car. An EKF whose prediction uses the commands the car received, the fitted speed loop,
the fitted single-track tyre model and a residual network (model_1c.py; filter logic ekf1c_core.py).

In the 1C chain it takes the place of robot_localization's ekf1: same inputs from sensor_prep, same kind of output
(odometry in the odom frame, rear axle), read by the particle filter (motion prior) and the state_assembler.

Subscribes
    /prep/wheel_twist   TwistWithCovarianceStamped   wheel speed (header stamp)         -> update v
    /prep/imu           Imu                          gyro yaw rate, calibrated (stamp)  -> update r
    /ackermann_cmd      AckermannDriveStamped        what the mux sent to the VESC: MPPI's /drive while LB is held,
                                                     the joystick's /teleop when the operator drives, nothing when
                                                     the deadman is released. Time = receive time (MPPI leaves the
                                                     stamp empty; the model's delays were fitted on receive times)
    /sensors/core       VescStateStamped             battery voltage, for the network (optional)
Publishes
    /ekf1c/odometry     Odometry    after every wheel-speed update (50 Hz), stamped with the filter time; pose and
                                    yaw rate as ekf1 (frame odom, child base_link), twist.linear.y = 0 (as ekf1)
    /ekf1c/diagnostics  FilterDiag  every update: innovation, S, NIS; sigma_diag = x, y, psi, v, r;
                                    stale_steering = predict steps without commands (cumulative)
    /ekf1c/state        Float64MultiArray  the full state and counters (labels in layout.dim[0].label)
Sensor dropout: if neither wheel speed nor gyro arrives for dropout_after s, a 50 Hz timer moves the filter to the
    current time with the model (commands keep coming) and publishes, so the particle filter and the assembler keep
    getting odometry. After max_dropout s it stops publishing (the estimate is no longer worth driving on).
"""
import os
import signal
from dataclasses import fields

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import TwistWithCovarianceStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64MultiArray, MultiArrayDimension
from state_estimation_msgs.msg import FilterDiag

from . import model_1c, se2
from .ekf1c_core import Filter1C, Noise1C

try:
    from vesc_msgs.msg import VescStateStamped
except ImportError:          # no VESC messages (e.g. a sim machine): the network uses its training-mean voltage
    VescStateStamped = None

STATE_LABELS = ('t', 'v', 'z', 'b', 'r', 'beta', 'psi', 'x', 'y', 'var_v', 'var_r', 'commands_ok', 'u', 'd', 'vbat',
                'late', 'dropped_old', 'resets', 'dropout_predicts', 'no_command_steps')
NOISE_FIELDS = [f.name for f in fields(Noise1C) if f.name != 'p0']


def _t(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class Ekf1C(Node):

    def __init__(self):
        super().__init__('ekf1c')
        dyn = ParameterDescriptor(dynamic_typing=True)
        dp, dn = model_1c.Params1C(), Noise1C()
        for f in fields(model_1c.Params1C):
            self.declare_parameter(f.name, getattr(dp, f.name), dyn)
        for n in NOISE_FIELDS:
            self.declare_parameter(n, getattr(dn, n), dyn)
        for n, v in (('wheel_topic', '/prep/wheel_twist'), ('gyro_topic', '/prep/imu'), ('cmd_topic', '/ackermann_cmd'),
                     ('battery_topic', '/sensors/core'), ('residual_file', ''), ('odom_frame', 'odom'),
                     ('base_frame', 'base_link'), ('use_residual', True), ('sub', 2), ('h_max', 0.01),
                     ('cmd_timeout', 1.0), ('late_tolerance', 0.03), ('reset_gap', 1.0), ('dropout_after', 0.1),
                     ('max_dropout', 1.0), ('publish_diagnostics', True), ('publish_state', True)):
            self.declare_parameter(n, v, dyn)
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        p = model_1c.Params1C(**{f.name: float(g(f.name)) for f in fields(model_1c.Params1C)})
        noise = Noise1C(**{n: float(g(n)) for n in NOISE_FIELDS})
        net = None
        if bool(g('use_residual')):
            path = g('residual_file') or self._default_residual()
            net = model_1c.Residual.from_json(path)
            self.get_logger().info(f"residual network: {path} ({net.meta.get('name', '')})")
        else:
            self.get_logger().warn('use_residual false: physics only (estimator "1C + tyre")')
        self.f = Filter1C(p, noise, net, sub=int(g('sub')), h_max=float(g('h_max')), cmd_timeout=float(g('cmd_timeout')),
                          late_tolerance=float(g('late_tolerance')), reset_gap=float(g('reset_gap')))
        self.dropout_after, self.max_dropout = float(g('dropout_after')), float(g('max_dropout'))
        self.odom_frame, self.base_frame = g('odom_frame'), g('base_frame')
        self.pub_diag_on, self.pub_state_on = bool(g('publish_diagnostics')), bool(g('publish_state'))
        self.t_rx_meas = None            # node-clock time of the last wheel or gyro message
        self.dropout_predicts = 0
        self.n_cmd = 0
        self.cmd_topic = g('cmd_topic')

        self.pub = self.create_publisher(Odometry, '/ekf1c/odometry', 10)
        self.pub_diag = self.create_publisher(FilterDiag, '/ekf1c/diagnostics', 10)
        self.pub_state = self.create_publisher(Float64MultiArray, '/ekf1c/state', 10)
        self.create_subscription(TwistWithCovarianceStamped, g('wheel_topic'), self.on_wheel, 20)
        self.create_subscription(Imu, g('gyro_topic'), self.on_gyro, 20)
        self.create_subscription(AckermannDriveStamped, self.cmd_topic, self.on_cmd, 20)
        if VescStateStamped is not None:
            self.create_subscription(VescStateStamped, g('battery_topic'), self.on_battery, 10)
        else:
            self.get_logger().warn('vesc_msgs not found: no battery voltage, the network uses its training mean')
        self.create_timer(0.02, self.on_timer)
        self.get_logger().info(f'ekf1c: {p}; {noise}; commands from {self.cmd_topic}, '
                               f"cmd_timeout {g('cmd_timeout')} s, dropout after {self.dropout_after} s")

    @staticmethod
    def _default_residual():
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('state_estimation'), 'config', 'ekf1c_residual.json')

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------------ inputs
    def on_cmd(self, msg):
        self.f.add_command(self._now(), msg.drive.speed, msg.drive.steering_angle)
        self.n_cmd += 1

    def on_battery(self, msg):
        self.f.add_battery(self._now(), msg.state.voltage_input)

    def on_wheel(self, msg):
        self._measure(msg.header.stamp, 'wheel', msg.twist.twist.linear.x)

    def on_gyro(self, msg):
        self._measure(msg.header.stamp, 'gyro', msg.angular_velocity.z)

    def _measure(self, stamp, sensor, y):
        self.t_rx_meas = self._now()
        r = self.f.measure(_t(stamp), sensor, y)
        if r is None:
            if self.f.ready and self.f.c.dropped_old:
                self.get_logger().warn(f'dropped a {sensor} message older than the filter time '
                                       f'({self.f.c.dropped_old} so far)', throttle_duration_sec=5.0)
            return
        if r['status'] == 'reset':
            self.get_logger().warn(f"no wheel speed / gyro for {r['dt']:.2f} s: speed and yaw rate restarted from the "
                                   'sensors (pose kept)')
        elif self.pub_diag_on:
            self._diag(stamp, sensor, r)
        if sensor == 'wheel':
            self._publish(self.f.t)
            if self.n_cmd == 0 and abs(self.f.X[model_1c.IV]) > 1.0:
                self.get_logger().warn(f'moving but no commands on {self.cmd_topic}: the filter runs without its '
                                       'model (like 1A). Is cmd_topic right?', throttle_duration_sec=10.0)

    def on_timer(self):
        """Sensor dropout: keep the odometry going on the model alone."""
        if not self.f.ready or self.t_rx_meas is None:
            return
        now = self._now()
        gap = now - self.t_rx_meas
        if gap < self.dropout_after:
            return
        if gap > self.max_dropout:
            self.get_logger().error(f'no wheel speed or gyro for {gap:.1f} s: /ekf1c/odometry stopped',
                                    throttle_duration_sec=2.0)
            return
        if now > self.f.t:
            self.f.predict_to(now)
            self.dropout_predicts += 1
            self._publish(self.f.t)
            self.get_logger().warn(f'no wheel speed or gyro for {gap:.2f} s: predicting from the commands',
                                   throttle_duration_sec=1.0)

    # ------------------------------------------------------------------ outputs
    def _publish(self, t):
        f = self.f
        X, P = f.X, f.P
        stamp = Time(nanoseconds=int(round(t * 1e9))).to_msg()
        o = Odometry()
        o.header.stamp = stamp
        o.header.frame_id = self.odom_frame
        o.child_frame_id = self.base_frame
        x, y, psi = f.pose()
        o.pose.pose.position.x, o.pose.pose.position.y = x, y
        q = o.pose.pose.orientation
        q.x, q.y, q.z, q.w = se2.quat_from_yaw(psi)
        idx = (model_1c.IX, model_1c.IY, model_1c.IPSI)
        pc = [0.0] * 36
        for i, a in enumerate((0, 1, 5)):
            for j, b in enumerate((0, 1, 5)):
                pc[a * 6 + b] = float(P[idx[i], idx[j]])
        pc[14] = pc[21] = pc[28] = 1e3
        o.pose.covariance = pc
        o.twist.twist.linear.x = float(X[model_1c.IV])
        o.twist.twist.angular.z = float(X[model_1c.IR])
        tc = [0.0] * 36
        iv, ir = model_1c.IV, model_1c.IR
        tc[0], tc[35], tc[5], tc[30] = float(P[iv, iv]), float(P[ir, ir]), float(P[iv, ir]), float(P[ir, iv])
        tc[7] = tc[14] = tc[21] = tc[28] = 1e3
        o.twist.covariance = tc
        self.pub.publish(o)
        if self.pub_state_on:
            inp = f.inputs(t)
            vals = [t, *X.tolist(), P[iv, iv], P[ir, ir], float(inp is not None),
                    inp['u'] if inp else np.nan, inp['d'] if inp else np.nan,
                    f.vbat.at(t) if len(f.vbat) else np.nan,
                    f.c.late, f.c.dropped_old, f.c.resets, self.dropout_predicts, f.c.no_command]
            s = Float64MultiArray()
            s.layout.dim = [MultiArrayDimension(label=','.join(STATE_LABELS), size=len(vals), stride=len(vals))]
            s.data = [float(v) for v in vals]
            self.pub_state.publish(s)

    def _diag(self, stamp, sensor, r):
        P, c = self.f.P, self.f.c
        d = FilterDiag()
        d.header.stamp = stamp
        d.sensor = 'speed' if sensor == 'wheel' else 'gyro'
        d.measurement = float(r['y'])
        d.innovation = float(r['innovation'])
        d.innovation_variance = float(r['S'])
        d.nis = float(r['nis'])
        d.dt = float(r['dt'])
        d.sigma_diag = [float(P[i, i]) for i in (model_1c.IX, model_1c.IY, model_1c.IPSI, model_1c.IV, model_1c.IR)]
        d.dropped_old, d.substeps, d.resets, d.stale_steering = c.dropped_old, 0, c.resets, c.no_command
        self.pub_diag.publish(d)


def main(args=None):
    rclpy.init(args=args)
    node = Ekf1C()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
