import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSHistoryPolicy, QoSReliabilityPolicy
from pymavlink import mavutil
from geometry_msgs.msg import Polygon, Point32
import numpy as np

import matplotlib
matplotlib.use("Agg")
from matplotlib.path import Path
from matplotlib.transforms import Bbox
import matplotlib.pyplot as plt

from mapper.filter import CertaintyKalmanFilter

from px4_msgs.msg import VehicleLocalPosition

FENCE = mavutil.mavlink.MAV_MISSION_TYPE_FENCE
VERTEX = mavutil.mavlink.MAV_CMD_NAV_FENCE_POLYGON_VERTEX_INCLUSION

R = 6378137.0
def latlon_to_ned(lat, lon, lat0, lon0):
    """Converts lat, lon distances into north east coordinates."""
    north = np.radians(lat - lat0) * R
    east = np.radians(lon - lon0) * R * np.cos(np.radians(lat0))
    return north, east


class MapperNode(Node):
    """ROS Node that maps a polygon into a fishnet grid and publishes.
    """
    def __init__(self):
        super().__init__("mapper_node")
        self.get_logger().info("MapperNode started")
        self.declare_parameter("mav_conn", "udpin:localhost:14540")

        ### sub for getting reference lat/lon
        px4_qos = QoSProfile(
            durability=QoSDurabilityPolicy.VOLATILE,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            self.local_position_callback,
            px4_qos
        )

        ### publish for polygon ###
        qos_profile_pub = QoSProfile(
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.pub = self.create_publisher(
            Polygon, 
            'search_polygon', 
            qos_profile_pub
        )

        self.conn = mavutil.mavlink_connection(self.get_parameter("mav_conn").value)
        self.conn.wait_heartbeat()
        self.get_logger().info("MAVlink connected")

        self.last = None
        self.poly, self.poly_msg = None, None
        self.xmin, self.ymin = None, None
        self.inside_cells, self.cells = None, None
        self.n_cols, self.n_rows = 0, 0
        self.cell_size = 3  # meters

        self.drone_ned = np.zeros(2)  # x, y
        self.heading = np.zeros(2)  # yaw, rad
        self.ref_lat, self.ref_lon = None, None

        self.create_timer(2.0, self.read_polygon)

    def read_polygon(self):
        """Read polygon from the GCS."""
        if self.ref_lat is None:
            self.get_logger().info("Waiting for PX4 origin...")
            return

        self.conn.mav.mission_request_list_send(self.conn.target_system, self.conn.target_component, FENCE)
        msg = self.conn.recv_match(type="MISSION_COUNT", blocking=True, timeout=5)

        if msg is None:
            self.get_logger().error('No MISSION_COUNT -- is a fence uploaded?')
            return

        poly = Polygon()
        for i in range(msg.count):
            self.conn.mav.mission_request_int_send(self.conn.target_system, self.conn.target_component, i, FENCE)
            it = self.conn.recv_match(type="MISSION_ITEM_INT", blocking=True, timeout=5)

            if it is not None and it.command == VERTEX:
                x, y = latlon_to_ned(it.x / 1e7, it.y / 1e7, self.ref_lat, self.ref_lon)
                poly.points.append(Point32(x=x, y=y, z=0.0)) 

        self.conn.mav.mission_ack_send(
            self.conn.target_system, self.conn.target_component,
            mavutil.mavlink.MAV_MISSION_ACCEPTED, FENCE
        )

        self.poly_msg = poly
        self.poly = np.array([[p.x, p.y] for p in poly.points])
        self.inside_cells
        if len(self.poly):
            self.generate_grid()

    def generate_grid(self):
        """Generate fishnet grid + init filter over polygon."""

        self.xmin, self.ymin = self.poly.min(axis=0)
        xmax, ymax = self.poly.max(axis=0)
        self.n_cols = int(np.ceil(((xmax - self.xmin) / self.cell_size).max()))
        self.n_rows = int(np.ceil(((ymax - self.ymin) / self.cell_size).max()))

        xs = self.xmin + np.arange(self.n_cols) * self.cell_size
        ys = self.ymin + np.arange(self.n_rows) * self.cell_size
        XX, YY = np.meshgrid(xs, ys)
        polygon_path = Path(self.poly)

        ### set all cells (inside/outside poly) & filter confidences ###
        self.cells = np.stack([YY, XX], axis=-1)
        self.inside_cells = np.array([
            polygon_path.intersects_bbox(Bbox.from_bounds(x, y, self.cell_size, self.cell_size))
            for x, y in zip(XX.ravel(), YY.ravel())
        ]).reshape(self.n_rows, self.n_cols)
        self.filter = CertaintyKalmanFilter((self.n_rows, self.n_cols), R=0.5)

        self.plot_to_file()
        self.pub.publish(self.poly_msg)

    def cell_to_ned(self, row, col):
        """Center of cell (row, col) in NED."""
        x = self.xmin + (col + 0.5) * self.cell_size
        y = self.ymin + (row + 0.5) * self.cell_size
        return x, y

    def get_cur_cell(self, x, y):
        """Get mapped cell row, col from world x, y."""
        gx, gy = x - self.xmin, y - self.ymin
        col = int(gx // self.cell_size)
        row = int(gy // self.cell_size)
        valid = 0 <= row < self.n_rows and 0 <= col < self.n_cols
        return row, col, valid

    def confidence(self):
        """Get confidence of all cells in grid."""
        return 1 - self.filter.P

    def local_position_callback(self, msg):
        """Gets local NED drone pos and heading."""
        if msg.xy_global and self.ref_lat is None:
            self.ref_lat, self.ref_lon = msg.ref_lat, msg.ref_lon
        self.drone_ned = np.array([msg.x, msg.y])
        self.heading = msg.heading

    def plot_to_file(self):
        if self.poly is None:
            return

        fig, ax = plt.subplots(figsize=(8,8), dpi=120)
        xe = self.xmin + np.arange(self.n_cols + 1) * self.cell_size
        ye = self.ymin + np.arange(self.n_rows + 1) * self.cell_size
        
        conf = np.where(self.inside_cells, self.confidence(), np.nan)
        mesh = ax.pcolormesh(xe, ye, conf, shading='flat')
        fig.colorbar(mesh, ax=ax, label='confidence')

        ax.plot(*np.vstack([self.poly, self.poly[:1]]).T, 'r-', lw=1.5)
        ax.set_aspect('equal')
        ax.set_xlabel('north (m)')
        ax.set_ylabel('east (m)')
        fig.savefig('./fig.png')
        plt.close(fig)

def main(args=None):
    rclpy.init(args=args)
    node = MapperNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
