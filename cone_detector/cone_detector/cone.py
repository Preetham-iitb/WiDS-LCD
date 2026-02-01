import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from rclpy.qos import qos_profile_sensor_data
import numpy as np
from math import hypot


class ConeDetector(Node):
    def __init__(self):
        super().__init__('cone_detector')

        self.subscription = self.create_subscription(
            PointCloud2,
            '/carmaker/pointcloud',
            self.pointcloud_callback,
            qos_profile_sensor_data
        )

        self.printed_once = False
        self.get_logger().info('Cone detector node started')

    def pointcloud_callback(self, msg):
        # Print only once to match expected output style
        if self.printed_once:
            return

        # --------------------------------------------------
        # 1. Convert PointCloud2 → NumPy
        # --------------------------------------------------
        points = []
        for p in point_cloud2.read_points(
            msg, field_names=("x", "y", "z"), skip_nans=True
        ):
            points.append([p[0], p[1], p[2]])

        if not points:
            return

        points = np.array(points)

        # --------------------------------------------------
        # 2. Remove ground points
        # --------------------------------------------------
        z_threshold = 0.1
        filtered = points[points[:, 2] > z_threshold]

        if len(filtered) == 0:
            return

        xy = filtered[:, :2]

        # --------------------------------------------------
        # 3. Manual DBSCAN
        # --------------------------------------------------
        eps = 0.3
        min_pts = 6

        labels = [-1] * len(xy)
        cluster_id = 0

        for i in range(len(xy)):
            if labels[i] != -1:
                continue

            neighbors = self.region_query(xy, i, eps)

            if len(neighbors) < min_pts:
                continue  # noise

            labels[i] = cluster_id
            seeds = neighbors.copy()

            while seeds:
                j = seeds.pop()
                if labels[j] == -1:
                    labels[j] = cluster_id
                    new_neighbors = self.region_query(xy, j, eps)
                    if len(new_neighbors) >= min_pts:
                        seeds.extend(new_neighbors)

            cluster_id += 1

        # --------------------------------------------------
        # 4–6. Compute and print cone centers
        # --------------------------------------------------
        for cid in range(cluster_id):
            cluster = xy[np.array(labels) == cid]
            cx = np.mean(cluster[:, 0])
            cy = np.mean(cluster[:, 1])

            print(f'Cone detected at x={cx:.2f}, y={cy:.2f}')

        self.printed_once = True

    def region_query(self, pts, idx, eps):
        neighbors = []
        for j in range(len(pts)):
            if hypot(
                pts[idx][0] - pts[j][0],
                pts[idx][1] - pts[j][1]
            ) <= eps:
                neighbors.append(j)
        return neighbors


def main():
    rclpy.init()
    node = ConeDetector()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
