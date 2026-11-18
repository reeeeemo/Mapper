import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy
from pymavlink import mavutil
from geometry_msgs.msg import Polygon, Point32

FENCE = mavutil.mavlink.MAV_MISSION_TYPE_FENCE
VERTEX = mavutil.mavlink.MAV_CMD_NAV_FENCE_POLYGON_VERTEX_INCLUSION

class MapperNode(Node):
    def __init__(self):
        super().__init__("mapper_node")
        self.get_logger().info("MapperNode started")
        self.declare_parameter("mav_conn", "udpin:localhost:14540")

        qos_profile = QoSProfile(
            depth=1,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL
        )

        self.pub = self.create_publisher(Polygon, 'search_polygon', qos_profile)

        self.conn = mavutil.mavlink_connection(self.get_parameter("mav_conn").value)
        self.conn.wait_heartbeat()
        self.get_logger().info("MAVlink connected")

        self.last = None
        self.create_timer(2.0, self.read_polygon)

    def read_polygon(self):
        self.conn.mav.mission_request_list_send(self.conn.target_system, self.conn.target_component, FENCE)
        msg = self.conn.recv_match(type="MISSION_COUNT", blocking=True, timeout=5)

        if msg is None:
            self.get_logger().error('No MISSION_COUNT -- is a fence uploaded?')
            return

        poly = Polygon()
        for i in range(msg.count):
            self.conn.mav.mission_request_int_send(self.conn.target_system, self.conn.target_component, i, FENCE)
            it = self.conn.recv_match(type="MISSION_ITEM_INT", blocking=True, timeout=5)

            if it is None:
                self.get_logger().error(f"Timed out on item {i}")
                return
            if it.command == VERTEX:
                poly.points.append(Point32(x=it.x / 1e7, y=it.y / 1e7, z=0.0)) 

        self.conn.mav.mission_ack_send(
            self.conn.target_system, self.conn.target_component,
            mavutil.mavlink.MAV_MISSION_ACCEPTED, FENCE
        )

        self.pub.publish(poly)
        self.get_logger().info(f"Published polygon with {len(poly.points)} vertices")

def main(args=None):
    rclpy.init(args=args)
    node = MapperNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
