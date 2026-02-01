import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud
import numpy as np
from math import hypot
from rclpy.qos import qos_profile_sensor_data


class ConeDetector(Node):
    def __init__(self):
        super().__init__('cone_detector')
        self.create_subscription(
            PointCloud,
            '/carmaker/pointcloud',
            self.pointcloud_callback,
            qos_profile_sensor_data
        )
        self.get_logger().info('Cone detector node started')

    def pointcloud_callback(self, msg):
        # -------------------------------
        # Step 1: Convert PointCloud → NumPy
        # -------------------------------
        points = []
        for p in msg.points:
            points.append([p.x, p.y, p.z])

        if not points:
            return

        points = np.array(points)

        # -------------------------------
        # Step 2: Ground removal
        # -------------------------------
        filtered = points[points[:, 2] > 0.1]
        if len(filtered) == 0:
            return

        xy = filtered[:, :2]

        # -------------------------------
        # Step 3: Manual DBSCAN
        # -------------------------------
        eps = 0.3
        min_pts = 6
        labels = [-1] * len(xy)
        cluster_id = 0

        for i in range(len(xy)):
            if labels[i] != -1:
                continue

            neighbors = self.region_query(xy, i, eps)
            if len(neighbors) < min_pts:
                continue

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

        # -------------------------------
        # Step 4: Compute cone centers
        # -------------------------------
        for cid in range(cluster_id):
            cluster = xy[np.array(labels) == cid]
            cx = np.mean(cluster[:, 0])
            cy = np.mean(cluster[:, 1])
            self.get_logger().info(
                f'Cone detected at x={cx:.2f}, y={cy:.2f}'
            )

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
