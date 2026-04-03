import threading
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
from sensor_msgs.msg import Image
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus
from cv_bridge import CvBridge, CvBridgeError
from rclpy.exceptions import ROSInterruptException
import signal


class RobotController(Node):

    def __init__(self):
        super().__init__("robot_controller")

        # Camera
        self.bridge = CvBridge()
        self.subscription = self.create_subscription(
            Image, "/camera/image_raw", self.callback, 10)

        # Movement publisher
        self.publisher = self.create_publisher(Twist, "/cmd_vel", 10)
        self.rate = self.create_rate(10)

        # Nav2 action client
        self._action_client = ActionClient(self, NavigateToPose, "navigate_to_pose")

        # Colour detection flags
        self.sensitivity = 10
        self.red_found = False
        self.green_found = False
        self.blue_found = False
        self.too_close = False
        self.blue_cx = None
        self.blue_area = 0
        self.image_width = 640

        # Navigation
        self.waypoints = [
            (-2.0,  -0.5),
            (-5.0,  -0.5),
            (-8.9,  -0.1),
            (-5.0,  -4.0),
            (-2.0,  -4.0),
            ( 2.0,  -4.0),
            ( 2.3,  -8.2),
            (-2.0,  -8.0),
            (-6.3,  -8.0),
            (-6.3,  -9.2),
        ]
        self.current_waypoint = 0
        self.navigating = False
        self.exploration_done = False

        # State machine
        self.state = "EXPLORING"
        self.get_logger().info("Robot Controller started! State: EXPLORING")

    # ─── CAMERA CALLBACK (exactly like lecturer solution) ───────────────────
    def callback(self, data):
        try:
            image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            self.get_logger().warn(f"CvBridge error: {e}")
            return

        self.image_width = image.shape[1]

        # Show raw camera feed
        cv2.namedWindow("camera_Feed", cv2.WINDOW_NORMAL)
        cv2.imshow("camera_Feed", image)
        cv2.resizeWindow("camera_Feed", 320, 240)
        cv2.waitKey(3)

        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # --- Colour masks ---
        # Red (two ranges because it wraps around 0/180)
        red_mask1 = cv2.inRange(hsv,
            np.array([0, 100, 100]),
            np.array([0 + self.sensitivity, 255, 255]))
        red_mask2 = cv2.inRange(hsv,
            np.array([180 - self.sensitivity, 100, 100]),
            np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)

        # Green (hue ~60)
        green_mask = cv2.inRange(hsv,
            np.array([60 - self.sensitivity, 100, 100]),
            np.array([60 + self.sensitivity, 255, 255]))

        # Blue (hue ~120)
        blue_mask = cv2.inRange(hsv,
            np.array([120 - self.sensitivity, 100, 100]),
            np.array([120 + self.sensitivity, 255, 255]))

        # --- Detect RED ---
        red_contours, _ = cv2.findContours(
            red_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if len(red_contours) > 0:
            c = max(red_contours, key=cv2.contourArea)
            if cv2.contourArea(c) > 100:
                (x, y), radius = cv2.minEnclosingCircle(c)
                cv2.circle(image, (int(x), int(y)), int(radius), (0, 0, 255), 2)
                cv2.putText(image, "RED", (int(x)-20, int(y)-int(radius)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                self.red_found = True
                self.get_logger().info(f"RED detected! Area: {cv2.contourArea(c):.0f}")

        # --- Detect GREEN ---
        green_contours, _ = cv2.findContours(
            green_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if len(green_contours) > 0:
            c = max(green_contours, key=cv2.contourArea)
            if cv2.contourArea(c) > 100:
                (x, y), radius = cv2.minEnclosingCircle(c)
                cv2.circle(image, (int(x), int(y)), int(radius), (0, 255, 0), 2)
                cv2.putText(image, "GREEN", (int(x)-20, int(y)-int(radius)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                self.green_found = True
                self.get_logger().info(f"GREEN detected! Area: {cv2.contourArea(c):.0f}")

        # --- Detect BLUE ---
        blue_contours, _ = cv2.findContours(
            blue_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if len(blue_contours) > 0:
            c = max(blue_contours, key=cv2.contourArea)
            if cv2.contourArea(c) > 100:
                (x, y), radius = cv2.minEnclosingCircle(c)
                cv2.circle(image, (int(x), int(y)), int(radius), (255, 0, 0), 2)
                cv2.putText(image, "BLUE", (int(x)-20, int(y)-int(radius)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                self.blue_found = True
                self.blue_cx = int(x)
                self.blue_area = cv2.contourArea(c)
                self.get_logger().info(f"BLUE detected! Area: {cv2.contourArea(c):.0f}")

        # Show annotated feed
        cv2.namedWindow("detection_Feed", cv2.WINDOW_NORMAL)
        cv2.imshow("detection_Feed", image)
        cv2.resizeWindow("detection_Feed", 320, 240)
        cv2.waitKey(3)

    # ─── NAVIGATION ─────────────────────────────────────────────────────────
    def send_goal(self, x, y):
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = "map"
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = x
        goal_msg.pose.pose.position.y = y
        goal_msg.pose.pose.orientation.w = 1.0
        self.get_logger().info(f"Navigating to: ({x}, {y})")
        self._action_client.wait_for_server()
        self._send_goal_future = self._action_client.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.goal_response_callback)
        self.navigating = True

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().info("Goal rejected! Moving to next.")
            self.navigating = False
            self.current_waypoint = (self.current_waypoint + 1) % len(self.waypoints)
            return
        self._goal_handle = goal_handle
        self.get_logger().info("Goal accepted!")
        self._get_result_future = goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.result_callback)

    def result_callback(self, future):
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info("Waypoint reached!")
        self.navigating = False
        self.current_waypoint = (self.current_waypoint + 1) % len(self.waypoints)

    def cancel_navigation(self):
        try:
            if hasattr(self, "_goal_handle"):
                self._goal_handle.cancel_goal_async()
                self.get_logger().info("Navigation cancelled!")
        except Exception as e:
            self.get_logger().warn(f"Cancel error: {e}")
        self.navigating = False
        self.exploration_done = True

    def explore(self):
        if not self.navigating and not self.exploration_done:
            x, y = self.waypoints[self.current_waypoint]
            self.send_goal(x, y)

    # ─── MOVEMENT ───────────────────────────────────────────────────────────
    def walk_forward(self):
        desired_velocity = Twist()
        desired_velocity.linear.x = 0.2
        for _ in range(30):
            self.publisher.publish(desired_velocity)
            self.rate.sleep()

    def walk_backward(self):
        desired_velocity = Twist()
        desired_velocity.linear.x = -0.2
        for _ in range(30):
            self.publisher.publish(desired_velocity)
            self.rate.sleep()

    def stop(self):
        desired_velocity = Twist()
        desired_velocity.linear.x = 0.0
        self.publisher.publish(desired_velocity)

    # ─── MAIN LOGIC ─────────────────────────────────────────────────────────
    def run(self):
        if self.state == "EXPLORING":
            self.explore()
            if self.blue_found:
                self.get_logger().info("BLUE detected! Switching to APPROACH.")
                self.cancel_navigation()
                self.state = "APPROACH"

        elif self.state == "APPROACH":
            if self.blue_area > 40000:
                self.get_logger().info("Close enough! Stopping.")
                self.stop()
                self.state = "DONE"
            elif self.blue_found:
                if self.blue_area > 30000:
                    self.walk_backward()
                else:
                    self.walk_forward()
            else:
                # Lost sight - rotate to find it
                twist = Twist()
                twist.angular.z = 0.3
                self.publisher.publish(twist)

        elif self.state == "DONE":
            self.stop()


def main():
    def signal_handler(sig, frame):
        robot.stop()
        rclpy.shutdown()

    rclpy.init(args=None)
    robot = RobotController()

    signal.signal(signal.SIGINT, signal_handler)
    thread = threading.Thread(target=rclpy.spin, args=(robot,), daemon=True)
    thread.start()

    try:
        while rclpy.ok():
            robot.run()
    except ROSInterruptException:
        pass

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
