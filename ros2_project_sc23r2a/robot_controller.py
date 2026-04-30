import threading
import sys
import time
import math
import signal

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.action import ActionClient

from geometry_msgs.msg import Twist, PoseStamped
from sensor_msgs.msg import Image
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus
from cv_bridge import CvBridge, CvBridgeError
from rclpy.exceptions import ROSInterruptException


def yaw_to_quaternion(yaw: float):
    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)
    return qz, qw


class Robot(Node):
    def __init__(self):
        super().__init__('robot_controller')

        # Publishers/subscribers
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.rate = self.create_rate(10)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.bridge = CvBridge()
        self.image_sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.camera_callback,
            sensor_qos
        )

        # Nav2
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.goal_handle = None
        self.navigating = False

        # Mission states
        self.state = "FOLLOW_PATH"
        self.current_waypoint = 0
        self.final_wp_index = 4
        self.final_search_start_time = None

        # Use ONLY these waypoints in order
        # (x, y, yaw, label)
        self.waypoints = [
            (-1.95, -5.75, -0.00143, "Exit room"),
            (-4.84,  1.46,  0.00247, "Red box checkpoint"),
            ( 1.82, -6.53,  0.00638, "Green box checkpoint"),
            ( 3.99, -10.50, -0.00143, "Right of green checkpoint"),
            (-2.29, -9.77,  0.00247, "Blue stop zone (within 1m)")
        ]

        # HSV settings
        self.sensitivity = 10

        # Detection flags
        self.red_found = False
        self.green_found = False
        self.blue_found = False

        # Blue approach tracking
        self.center_x = None
        self.image_center_x = 320
        self.center_tolerance = 70

        self.blue_contour_area = 0
        self.blue_detection_threshold = 1200

        # Area target for "within ~1m"
        # You may tune this slightly after one run if needed.
        self.target_area = 18000
        self.area_tolerance = 5000
        self.max_speed = 0.18

        self.stable_count = 0
        self.stable_threshold = 3
        self.is_stable = False

        # Logging throttle
        self.frame_count = 0
        self.log_every_n_frames = 15

        self.get_logger().info("=" * 60)
        self.get_logger().info("Robot started")
        self.get_logger().info("Mission: follow fixed route, then stop within 1m of blue box")
        self.get_logger().info("Blue detections before final waypoint are ignored for control")
        self.get_logger().info("=" * 60)

    # -------------------------
    # Camera processing
    # -------------------------
    def camera_callback(self, data):
        try:
            image = self.bridge.imgmsg_to_cv2(data, 'bgr8')
        except CvBridgeError:
            return

        self.frame_count += 1
        log_this = (self.frame_count % self.log_every_n_frames == 0)

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Green
        hsv_green_lower = np.array([60 - self.sensitivity, 100, 100])
        hsv_green_upper = np.array([60 + self.sensitivity, 255, 255])

        # Blue
        hsv_blue_lower = np.array([110 - self.sensitivity, 100, 100])
        hsv_blue_upper = np.array([110 + self.sensitivity, 255, 255])

        # Red in OpenCV HSV needs two ranges
        red_lower_1 = np.array([0, 100, 100])
        red_upper_1 = np.array([self.sensitivity, 255, 255])
        red_lower_2 = np.array([180 - self.sensitivity, 100, 100])
        red_upper_2 = np.array([180, 255, 255])

        green_mask = cv2.inRange(hsv, hsv_green_lower, hsv_green_upper)
        blue_mask = cv2.inRange(hsv, hsv_blue_lower, hsv_blue_upper)
        red_mask_1 = cv2.inRange(hsv, red_lower_1, red_upper_1)
        red_mask_2 = cv2.inRange(hsv, red_lower_2, red_upper_2)
        red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

        # Reset per frame
        self.red_found = False
        self.green_found = False
        self.blue_found = False
        self.blue_contour_area = 0
        self.center_x = None

        # GREEN
        green_contours, _ = cv2.findContours(green_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if green_contours:
            c = max(green_contours, key=cv2.contourArea)
            area = cv2.contourArea(c)
            if area > 100:
                (x, y), radius = cv2.minEnclosingCircle(c)
                cv2.circle(image, (int(x), int(y)), int(radius), (0, 255, 0), 2)
                cv2.putText(image, "GREEN", (int(x) - 30, int(y) - int(radius) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                self.green_found = True
                if log_this:
                    self.get_logger().info(f"[GREEN DETECTED] area={area:.0f}")

        # RED
        red_contours, _ = cv2.findContours(red_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if red_contours:
            c = max(red_contours, key=cv2.contourArea)
            area = cv2.contourArea(c)
            if area > 100:
                (x, y), radius = cv2.minEnclosingCircle(c)
                cv2.circle(image, (int(x), int(y)), int(radius), (0, 0, 255), 2)
                cv2.putText(image, "RED", (int(x) - 20, int(y) - int(radius) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                self.red_found = True
                if log_this:
                    self.get_logger().info(f"[RED DETECTED] area={area:.0f}")

        # BLUE
        blue_contours, _ = cv2.findContours(blue_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if blue_contours:
            c = max(blue_contours, key=cv2.contourArea)
            area = cv2.contourArea(c)
            if area > self.blue_detection_threshold:
                (x, y), radius = cv2.minEnclosingCircle(c)
                cv2.circle(image, (int(x), int(y)), int(radius), (255, 0, 0), 2)
                cv2.putText(image, "BLUE", (int(x) - 20, int(y) - int(radius) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                self.blue_found = True
                self.blue_contour_area = area
                self.center_x = int(x)
                if log_this:
                    self.get_logger().info(
                        f"[BLUE DETECTED] area={area:.0f}, center_x={self.center_x}"
                    )

        cv2.namedWindow('camera_Feed', cv2.WINDOW_NORMAL)
        cv2.imshow('camera_Feed', image)
        cv2.resizeWindow('camera_Feed', 320, 240)
        cv2.waitKey(1)

    # -------------------------
    # Navigation
    # -------------------------
    def send_goal(self, x, y, yaw, name=""):
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = "map"
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()

        goal_msg.pose.pose.position.x = x
        goal_msg.pose.pose.position.y = y

        qz, qw = yaw_to_quaternion(yaw)
        goal_msg.pose.pose.orientation.z = qz
        goal_msg.pose.pose.orientation.w = qw

        self.get_logger().info("-" * 60)
        self.get_logger().info(f"Navigating to waypoint {self.current_waypoint + 1}/{len(self.waypoints)}")
        self.get_logger().info(f"{name}: x={x:.2f}, y={y:.2f}, yaw={yaw:.5f}")

        self.nav_client.wait_for_server()
        self._send_goal_future = self.nav_client.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.goal_response_callback)
        self.navigating = True

    def goal_response_callback(self, future):
        self.goal_handle = future.result()
        if not self.goal_handle.accepted:
            self.get_logger().warn("Goal rejected, skipping waypoint")
            self.navigating = False
            self.current_waypoint += 1
            return

        self.get_logger().info("Goal accepted")
        self._get_result_future = self.goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.result_callback)

    def result_callback(self, future):
        result = future.result()
        status = result.status

        name = self.waypoints[self.current_waypoint][3] if self.current_waypoint < len(self.waypoints) else "Unknown"

        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info(f"Arrived at: {name}")
        else:
            self.get_logger().warn(f"Navigation ended with status: {status}")

        just_finished = self.current_waypoint
        self.navigating = False
        self.current_waypoint += 1

        # Once final waypoint is reached, switch to final blue handling
        if just_finished == self.final_wp_index:
            self.get_logger().info("=" * 60)
            self.get_logger().info("Reached final blue stop zone")
            self.get_logger().info("Now checking blue box and holding within 1m")
            self.get_logger().info("=" * 60)
            self.state = "FINAL_BLUE"

    def cancel_navigation(self):
        try:
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()
                self.get_logger().info("Navigation cancelled")
        except Exception as e:
            self.get_logger().warn(f"Cancel error: {e}")
        self.navigating = False

    def explore(self):
        if self.navigating:
            return

        if self.current_waypoint >= len(self.waypoints):
            return

        x, y, yaw, name = self.waypoints[self.current_waypoint]
        self.send_goal(x, y, yaw, name)

    # -------------------------
    # Motion helpers
    # -------------------------
    def publish_stop(self):
        v = Twist()
        v.linear.x = 0.0
        v.angular.z = 0.0
        self.cmd_pub.publish(v)

    def maintain_blue_distance(self):
        """
        Only used AFTER the robot has already reached the final blue stop zone.
        So blue cannot interrupt the red/green route anymore.
        """
        v = Twist()

        # If blue is not visible yet, slowly rotate and search.
        # But since the final waypoint is already within 1m of the blue box,
        # we do not drive away blindly.
        if not self.blue_found or self.center_x is None:
            if self.final_search_start_time is None:
                self.final_search_start_time = time.time()

            elapsed = time.time() - self.final_search_start_time

            if elapsed < 8.0:
                v.angular.z = 0.20
                v.linear.x = 0.0
                self.cmd_pub.publish(v)
                return False
            else:
                self.get_logger().info("Blue not visible after final search timeout - stopping at final waypoint")
                self.publish_stop()
                self.state = "DONE"
                return True

        # Blue is visible, reset search timer
        self.final_search_start_time = None

        x_offset = self.center_x - self.image_center_x
        centered = abs(x_offset) < self.center_tolerance

        if not centered:
            v.angular.z = 0.20 if x_offset < 0 else -0.20
            v.linear.x = 0.03
            self.stable_count = 0
            self.cmd_pub.publish(v)
            return False

        # Centered: now control distance
        area_error = self.blue_contour_area - self.target_area
        in_range = abs(area_error) < self.area_tolerance

        if in_range:
            self.stable_count += 1
            v.linear.x = 0.0
            v.angular.z = 0.0
            self.cmd_pub.publish(v)

            if self.stable_count >= self.stable_threshold:
                self.get_logger().info("=" * 60)
                self.get_logger().info("MISSION COMPLETE")
                self.get_logger().info("Robot stopped within ~1m of the blue box")
                self.get_logger().info("=" * 60)
                self.state = "DONE"
                return True

            return False

        self.stable_count = 0

        # Too close -> back up
        if self.blue_contour_area > self.target_area:
            v.linear.x = -0.10
            v.angular.z = 0.0
        else:
            # Too far -> creep forward
            v.linear.x = min(self.max_speed, 0.12)
            v.angular.z = 0.0

        self.cmd_pub.publish(v)
        return False


def main():
    def signal_handler(sig, frame):
        robot.publish_stop()
        rclpy.shutdown()
        sys.exit(0)

    rclpy.init(args=None)
    robot = Robot()

    signal.signal(signal.SIGINT, signal_handler)

    spin_thread = threading.Thread(target=rclpy.spin, args=(robot,), daemon=True)
    spin_thread.start()

    try:
        while rclpy.ok():
            if robot.state == "FOLLOW_PATH":
                robot.explore()

            elif robot.state == "FINAL_BLUE":
                robot.maintain_blue_distance()

            elif robot.state == "DONE":
                robot.publish_stop()

            time.sleep(0.05)

    except ROSInterruptException:
        pass
    finally:
        robot.publish_stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
