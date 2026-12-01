import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSHistoryPolicy, QoSReliabilityPolicy
from pymavlink import mavutil
from geometry_msgs.msg import Polygon, Point32, PointStamped
import numpy as np
import cv2

from px4_msgs.msg import VehicleLocalPosition
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from mapper.grid import Grid
from dataclasses import dataclass

### mavlink / other constants ###
FENCE = mavutil.mavlink.MAV_MISSION_TYPE_FENCE
VERTEX = mavutil.mavlink.MAV_CMD_NAV_FENCE_POLYGON_VERTEX_INCLUSION
R = 6378137.0  # earth mean rad (6,371,000 meters)

### TODO: put these into a yaml ###
CAMERA_TILT = 45.0
CAMERA_OFFSET = (0.0, 0.0, 0.15)
COLS_PX = 848
ROWS_PX = 480

@dataclass
class Camera:
    tilt: float = 45.0
    offset: tuple = (0.0, 0.0, 0.15)
    cols_px: int = 848
    rows_px: int = 480
    fx: float = 87.0
    fy: float = 58.0
    min_sin: float = np.tan(np.radians(10.0))
    tx: float = np.tan(np.radians(fx/2))
    ty: float = np.tan(np.radians(fy/2))
    max_range: float = 15.0  # metre

    M: np.ndarray = None

    def __post_init__(self):
        ### Convert cam mat to [R, D, F] ###
        t = np.radians(self.tilt)
        f = np.array([np.cos(t), 0.0, np.sin(t)])
        r = np.array([0.0, 1.0, 0.0])
        self.M = np.stack([r, np.cross(f, r), f])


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
        self.bridge = CvBridge()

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
        self.create_subscription(
            Image,
            '/depth_camera',
            self.image_callback,
            px4_qos
        )
        self.cam = Camera()

        ### publish for conf map + current target cell ###
        qos_profile_pub = QoSProfile(
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.conf_pub = self.create_publisher(
            OccupancyGrid,
            "mapper/confidence_grid",
            qos_profile_pub
        )
        self.cell_pub = self.create_publisher(
            PointStamped,
            "mapper/target_cell",
            qos_profile_pub
        )

        self.conn = mavutil.mavlink_connection(self.get_parameter("mav_conn").value)
        self.conn.wait_heartbeat()
        self.get_logger().info("MAVlink connected")

        ### load up all polygon vars and start waiting for mission ###
        self._grid = Grid()
        self.poly_msg = None
        self.cur_cell = None  # r, c

        self.drone_ned = np.zeros(3)  # x, y, z
        self.heading = 0.0
        self.ref_lat, self.ref_lon = None, None

        self.poly_timer = self.create_timer(5.0, self.read_polygon)
        self.create_timer(0.02, self.conf_map_callback)
        self.create_timer(0.02, self.target_cell_callback)

    def conf_map_callback(self):
        """Publish confidence map. Assumes ENU for conversion."""
        if self._grid.filter is None:
            return
        _map = OccupancyGrid()
        _map.header.stamp = self.get_clock().now().to_msg()
        _map.header.frame_id = "map"

        _map.info.resolution = float(self._grid.cell_size)
        _map.info.height = self._grid.n_rows
        _map.info.width = self._grid.n_cols
        _map.info.origin.position.x = float(self._grid.xmin)
        _map.info.origin.position.y = float(self._grid.ymin)
        _map.info.origin.orientation.w = 1.0

        conf = np.round(self._grid.confidence*100).astype(np.int8)
        conf[~self._grid.inside_cells] = -1
        _map.data = conf.ravel().tolist()

        self.conf_pub.publish(_map)

    def target_cell_callback(self):
        """Publish target cell."""
        ### checks whether drone arrived in cell or confidence is above threshold ###
        if self._grid.filter is None:
            return

        if self.cur_cell is not None:
            cell_pos = np.array(self._grid.cell_to_ned(*self.cur_cell))
            arrived = np.linalg.norm(cell_pos - self.drone_ned[:2]) < self._grid.cell_size
            done_with_it = self._grid.confidence[*self.cur_cell] > 0.95
            if not (done_with_it or arrived):
                return

        ### pick new cell to target, mask out any out of FOV ###
        # tiebreaker is dist, main qualifier is confidence
        dist = np.hypot(self._grid.cell_cx - self.drone_ned[0], self._grid.cell_cy - self.drone_ned[1])
        near_edge = np.maximum(
            self._grid.cell_size, 
            -self.drone_ned[2] / np.tan(np.radians(CAMERA_TILT + 29))
        )
        viewable = dist > near_edge

        conf_m = np.where(self._grid.inside_cells & viewable, self._grid.confidence > 0.95, np.inf)
        order = np.lexsort((dist.reshape(-1), conf_m.reshape(-1)), axis=-1)[:1]
        row, col = np.unravel_index(order, (self._grid.n_rows, self._grid.n_cols))
        r, c = int(row[0]), int(col[0])
        cx, cy = self._grid.cell_cx[r, c], self._grid.cell_cy[r, c]

        self.cur_cell = (r, c)

        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.point.x, msg.point.y, msg.point.z = float(cx), float(cy), 0.0
        self.cell_pub.publish(msg)

    def read_polygon(self):
        """Read polygon from the GCS mission."""
        if self.ref_lat is None:
            self.get_logger().info("Waiting for PX4 origin...")
            return

        ### request for mavlink mission ###
        self.conn.mav.mission_request_list_send(self.conn.target_system, self.conn.target_component, FENCE)
        msg = self.conn.recv_match(type="MISSION_COUNT", blocking=True, timeout=5)

        if msg is None:
            self.get_logger().error('No MISSION_COUNT -- is a fence uploaded?')
            return

        ### for each item in the mission find vertex and set geofence ###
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

        new_poly = np.array([[p.x, p.y] for p in poly.points])
        if len(new_poly) < 3:
            return

        if self._grid.poly is not None and np.array_equal(new_poly, self._grid.poly):
            return

        self.get_logger().info(f"Fence changed ({len(new_poly)} vertices)")
        self.poly_msg = poly
        poly = new_poly
        self._grid.load_poly(poly)
        self.cur_cell = None
        self._grid.plot_to_file()

    def local_position_callback(self, msg):
        """Gets local NED drone pos and heading."""
        if msg.xy_global and self.ref_lat is None:
            self.ref_lat, self.ref_lon = msg.ref_lat, msg.ref_lon
        self.drone_ned = np.array([msg.x, msg.y, msg.z])
        self.heading = msg.heading

    def visible(self, pos, cam: Camera, R, pts):
        """Point to cam projection via pinhole model, return if pt in FOV range."""
        p_cam = pos + R @ cam.offset

        dist_line = pts - p_cam
        cam_frame_line = (cam.M @ R.T @ dist_line.T).T

        in_frustum = (
            (cam_frame_line[:, 2] > 0)
            & (np.abs(cam_frame_line[:, 0]) <= cam.tx*cam_frame_line[:, 2])
            & (np.abs(cam_frame_line[:, 1]) <= cam.ty*cam_frame_line[:, 2])
        )

        dist = np.linalg.norm(dist_line, axis=1)
        grazing = dist_line[:, 2] / dist

        ok = (
            in_frustum
            & (grazing >= cam.min_sin)
            & (dist <= cam.max_range)
        )
        return ok

    def image_callback(self, msg):
        if self._grid.poly is None:
            return
        # TODO: add vision model inference on obstacles and define occlusion if needed
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

        # rotation around z axis (yaw) offset.
        R = np.array([
            [np.cos(self.heading), -np.sin(self.heading), 0],
            [np.sin(self.heading), np.cos(self.heading), 0],
            [0, 0, 1]
        ])

        seen = self.visible(
            self.drone_ned, self.cam, R, self._grid.visibility_cell_pts.reshape(-1, 3)
        ).reshape(self._grid.n_rows, self._grid.n_cols, 9).mean(-1)
        seen *= self._grid.inside_cells

        ### get noise measurements based on range to cam ###
        # TODO: add image x, y actualities and z
        rng = np.linalg.norm(np.stack([
            self._grid.cell_cx - self.drone_ned[0],
            self._grid.cell_cy - self.drone_ned[1],
            np.full_like(self._grid.cell_cx, -self.drone_ned[2])
        ], axis=-1), axis=-1)
        R_meas = (1 + 3 * (rng / 28.0) ** 2)

        self._grid.update_certainties(
            idx=np.nonzero(seen), 
            detected=seen[seen > 0].astype(np.float32),
            noise=R_meas[seen > 0] / seen[seen>0]
        )


def main(args=None):
    rclpy.init(args=args)
    node = MapperNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
