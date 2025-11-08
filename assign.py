"""
Path Planning Sample Code with RRT*

author: Ahmed Qureshi, code adapted from AtsushiSakai(@Atsushi_twi)

"""

import argparse
import random
import math
import copy
from http.client import UnimplementedFileMode

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import time


def diff(v1, v2):
    """
    Computes the difference v1 - v2, assuming v1 and v2 are both vectors
    """
    return [x1 - x2 for x1, x2 in zip(v1, v2)]


def magnitude(v):
    """
    Computes the magnitude of the vector v.
    """
    return math.sqrt(sum([x * x for x in v]))


def dist(p1, p2):
    """
    Computes the Euclidean distance (L2 norm) between two points p1 and p2
    """
    return magnitude(diff(p1, p2))


class RRT():
    """
    Class for RRT Planning
    """

    def __init__(self, start, goal, obstacleList, randArea, alg, geom, dof=2, expandDis=0.05, goalSampleRate=5,
                 maxIter=100):
        """
        Sets algorithm parameters

        start:Start Position [x,y]
        goal:Goal Position [x,y]
        obstacleList:obstacle Positions [[x,y,width,height],...]
        randArea:Ramdom Samping Area [min,max]

        """
        self.start = Node(start)
        self.end = Node(goal)
        self.obstacleList = obstacleList
        self.minrand = randArea[0]
        self.maxrand = randArea[1]
        self.alg = alg
        self.geom = geom
        self.dof = dof

        self.expandDis = expandDis
        self.goalSampleRate = goalSampleRate
        self.maxIter = maxIter

        self.goalfound = False
        self.solutionSet = set()

    def planning(self, animation=False):
        """
        Implements the RTT (or RTT*) algorithm, following the pseudocode in the handout.
        You should read and understand this function, but you don't have to change any of its code - just implement the 3 helper functions.

        animation: flag for animation on or off
        """

        self.nodeList = [self.start]
        for i in range(self.maxIter):
            rnd = self.generatesample()
            nind = self.GetNearestListIndex(self.nodeList, rnd)

            rnd_valid, rnd_cost = self.steerTo(rnd, self.nodeList[nind])

            if (rnd_valid):
                newNode = copy.deepcopy(rnd)
                newNode.parent = nind
                newNode.cost = rnd_cost + self.nodeList[nind].cost

                if self.alg == 'rrtstar':
                    nearinds = self.find_near_nodes(newNode)  # you'll implement this method
                    newParent = self.choose_parent(newNode, nearinds)  # you'll implement this method
                else:
                    newParent = None

                # insert newNode into the tree
                if newParent is not None:
                    newNode.parent = newParent
                    newNode.cost = dist(newNode.state, self.nodeList[newParent].state) + self.nodeList[newParent].cost
                else:
                    pass  # nind is already set as newNode's parent
                self.nodeList.append(newNode)
                newNodeIndex = len(self.nodeList) - 1
                self.nodeList[newNode.parent].children.add(newNodeIndex)

                if self.alg == 'rrtstar':
                    self.rewire(newNode, newNodeIndex, nearinds)  # you'll implement this method

                if self.is_near_goal(newNode):
                    self.solutionSet.add(newNodeIndex)
                    self.goalfound = True

                if animation:
                    self.draw_graph(rnd.state)

        return self.get_path_to_goal()

    def choose_parent(self, newNode, nearinds):
        """
        Selects the best parent for newNode. This should be the one that results in newNode having the lowest possible cost.

        newNode: the node to be inserted
        nearinds: a list of indices. Contains nodes that are close enough to newNode to be considered as a possible parent.

        Returns: index of the new parent selected
        """
        min_cost = float('inf')
        best_parent_idx = None

        for i in nearinds:
            parent = self.nodeList[i]
            collision_free, cost = self.steerTo(parent, newNode)
            if collision_free:
                path_cost = parent.cost + cost
                if path_cost < min_cost:
                    min_cost = path_cost
                    best_parent_idx = i

        return best_parent_idx

    def steerTo(self, dest, source):
        """
        Charts a route from source to dest, and checks whether the route is collision-free.
        Discretizes the route into small steps, and checks for a collision at each step.

        This function is used in planning() to filter out invalid random samples. You may also find it useful
        for implementing the functions in question 1.

        dest: destination node
        source: source node

        returns: (success, cost) tuple
            - success is True if the route is collision free; False otherwise.
            - cost is the distance from source to dest, if the route is collision free; or None otherwise.
        """

        newNode = copy.deepcopy(source)

        DISCRETIZATION_STEP = self.expandDis

        dists = np.zeros(self.dof, dtype=np.float32)
        for j in range(0, self.dof):
            dists[j] = dest.state[j] - source.state[j]

        distTotal = magnitude(dists)

        if distTotal > 0:
            incrementTotal = distTotal / DISCRETIZATION_STEP
            for j in range(0, self.dof):
                dists[j] = dists[j] / incrementTotal

            numSegments = int(math.floor(incrementTotal)) + 1

            stateCurr = np.zeros(self.dof, dtype=np.float32)
            for j in range(0, self.dof):
                stateCurr[j] = newNode.state[j]

            stateCurr = Node(stateCurr)

            for i in range(0, numSegments):

                if not self.__CollisionCheck(stateCurr):
                    return (False, None)

                for j in range(0, self.dof):
                    stateCurr.state[j] += dists[j]

            if not self.__CollisionCheck(dest):
                return (False, None)

            return (True, distTotal)
        else:
            return (False, None)

    def generatesample(self):
        """
        Randomly generates a sample, to be used as a new node.
        This sample may be invalid - if so, call generatesample() again.

        You will need to modify this function for question 3 (if self.geom == 'rectangle')

        returns: random c-space vector
        """
        if random.randint(0, 100) > self.goalSampleRate:
            sample = []
            for j in range(0, self.dof):
                sample.append(random.uniform(self.minrand, self.maxrand))
            if self.geom == 'rectangle':
                theta = random.uniform(0, 2 * math.pi)
                sample.append(theta)
            rnd = Node(sample)
        else:
            rnd = self.end
        # print(rnd.state)
        return rnd

    def is_near_goal(self, node):
        """
        node: the location to check

        Returns: True if node is within 5 units of the goal state; False otherwise
        """
        d = dist(node.state, self.end.state)
        if d < 5.0:
            return True
        return False

    @staticmethod
    def get_path_len(path):
        """
        path: a list of coordinates

        Returns: total length of the path
        """
        pathLen = 0
        for i in range(1, len(path)):
            pathLen += dist(path[i], path[i - 1])

        return pathLen

    def gen_final_course(self, goalind):
        """
        Traverses up the tree to find the path from start to goal

        goalind: index of the goal node

        Returns: a list of coordinates, representing the path backwards. Traverse this list in reverse order to follow the path from start to end
        """
        path = [self.end.state]
        while self.nodeList[goalind].parent is not None:
            node = self.nodeList[goalind]
            path.append(node.state)
            goalind = node.parent
        path.append(self.start.state)
        return path

    def find_near_nodes(self, newNode):
        """
        Finds all nodes in the tree that are "near" newNode.
        See the assignment handout for the equation defining the cutoff point (what it means to be "near" newNode)

        newNode: the node to be inserted.

        Returns: a list of indices of nearby nodes.
        """
        # Use this value of gamma
        GAMMA = 50
        near_nodes = []
        i = len(self.nodeList)
        n = len(newNode.state)
        R = GAMMA * (math.log(i) / i) ** (1 / n)
        for cur_node_idx in range(len(self.nodeList)):
            d = dist(self.nodeList[cur_node_idx].state, newNode.state)
            # d <= GAMMA * (log(i) / i) ^ (1 / n)
            if d <= R:
                near_nodes.append(cur_node_idx)
        return near_nodes

    def rewire(self, newNode, newNodeIndex, nearinds):
        """
        Should examine all nodes near newNode, and decide whether to "rewire" them to go through newNode.
        Recall that a node should be rewired if doing so would reduce its cost.

        newNode: the node that was just inserted
        newNodeIndex: the index of newNode
        nearinds: list of indices of nodes near newNode
        """
        for i in nearinds:
            # parent -> new_ndoe -> node_prime(x')
            node_prime = self.nodeList[i]
            collision_free, local_cost = self.steerTo(newNode, node_prime)
            if collision_free and newNode.cost + local_cost < node_prime.cost:
                # rewire
                if node_prime.parent is not None:  # root
                    self.nodeList[node_prime.parent].children.remove(i)

                node_prime.parent = newNodeIndex
                node_prime.cost = newNode.cost + local_cost
                newNode.children.add(i)

    def GetNearestListIndex(self, nodeList, rnd):
        """
        Searches nodeList for the closest vertex to rnd

        nodeList: list of all nodes currently in the tree
        rnd: node to be added (not currently in the tree)

        Returns: index of nearest node
        """
        dlist = []
        for node in nodeList:
            dlist.append(dist(rnd.state, node.state))

        minind = dlist.index(min(dlist))

        return minind

    def __CollisionCheck(self, node):
        """
        Checks whether a given configuration is valid. (collides with obstacles)

        You will need to modify this for question 2 (if self.geom == 'circle') and question 3 (if self.geom == 'rectangle')
        """
        s = np.zeros(2, dtype=np.float32)
        s[0] = node.state[0]
        s[1] = node.state[1]

        for (ox, oy, sizex, sizey) in self.obstacleList:
            if self.geom == 'circle':
                R = 1
                nearest_x = max(ox, min(s[0], ox + sizex))
                nearest_y = max(oy, min(s[1], oy + sizey))

                dx = s[0] - nearest_x
                dy = s[1] - nearest_y

                if (dx * dx + dy * dy) <= R * R:
                    return False

            elif self.geom == 'rectangle':
                obs = [ox, oy, ox + sizex, oy + sizey]
                obstacle_vertices = np.array([
                    (obs[0], obs[1]),
                    (obs[2], obs[1]),
                    (obs[2], obs[3]),
                    (obs[0], obs[3])
                ])

                BODY_W = 3
                BODY_H = 1.5
                BODY_HALF_W = BODY_W / 2
                BODY_HALF_H = BODY_H / 2
                body_local_vertices = [
                    (-BODY_HALF_W, -BODY_HALF_H),
                    (BODY_HALF_W, -BODY_HALF_H),
                    (BODY_HALF_W, BODY_HALF_H),
                    (-BODY_HALF_W, BODY_HALF_H),
                ]

                theta = 0 # init point doesnt have theta
                if len(node.state) == 3:
                    theta = node.state[2]
                cx, cy = s

                # rotate body
                rotated_body = []
                for x, y in body_local_vertices:
                    x_rot = x * math.cos(theta) - y * math.sin(theta)
                    y_rot = x * math.sin(theta) + y * math.cos(theta)
                    rotated_body.append((cx + x_rot, cy + y_rot))

                rotated_body = np.array(rotated_body)

                # calc noraml
                axes = []
                for i in range(len(rotated_body)):
                    x1, y1 = rotated_body[i]
                    x2, y2 = rotated_body[(i + 1) % len(rotated_body)]
                    edge = (x2 - x1, y2 - y1)
                    length = math.hypot(edge[0], edge[1])
                    axes.append((-edge[1] / length, edge[0] / length))


                axes.extend([(1, 0), (0, 1)]) #obs normal

                #overlay test
                collide = True
                for v in axes:
                    v = np.array(v)
                    body_proj = rotated_body.dot(v)
                    obs_proj = obstacle_vertices.dot(v)
                    #p_a_min <= p_b_max and p_b_min <= p_a_max
                    if not (obs_proj.min() <= body_proj.max() and body_proj.min() <= obs_proj.max()):
                        collide = False
                        break

                if collide:
                    return False
            else:
                half_w = sizex / 2.0
                half_l = sizey / 2.0
                obs = [ox + half_w, oy + half_l]
                if abs(obs[0] - s[0]) <= sizex / 2.0 and abs(obs[1] - s[1]) <= sizey / 2.0:
                    return False

        return True  # safe'''

    def get_path_to_goal(self):
        """
        Traverses the tree to chart a path between the start state and the goal state.
        There may be multiple paths already discovered - if so, this returns the shortest one

        Returns: a list of coordinates, representing the path backwards; if a path has been found; None otherwise
        """
        if self.goalfound:
            goalind = None
            mincost = float('inf')
            for idx in self.solutionSet:
                cost = self.nodeList[idx].cost + dist(self.nodeList[idx].state, self.end.state)
                if goalind is None or cost < mincost:
                    goalind = idx
                    mincost = cost
            return self.gen_final_course(goalind)
        else:
            return None

    def draw_graph(self, rnd=None):
        """
        Draws the state space, with the tree, obstacles, and shortest path (if found). Useful for visualization.

        You will need to modify this for question 2 (if self.geom == 'circle') and question 3 (if self.geom == 'rectangle')
        """
        plt.clf()
        # for stopping simulation with the esc key.
        plt.gcf().canvas.mpl_connect(
            'key_release_event',
            lambda event: [exit(0) if event.key == 'escape' else None])

        for (ox, oy, sizex, sizey) in self.obstacleList:
            rect = mpatches.Rectangle((ox, oy), sizex, sizey, fill=True, color="purple", linewidth=0.1)
            plt.gca().add_patch(rect)

        for node in self.nodeList:
            if node.parent is not None:
                if node.state is not None:
                    plt.plot([node.state[0], self.nodeList[node.parent].state[0]], [
                        node.state[1], self.nodeList[node.parent].state[1]], "-g")

        if self.goalfound:
            path = self.get_path_to_goal()
            x = [p[0] for p in path]
            y = [p[1] for p in path]
            plt.plot(x, y, '-r')
            if self.geom == 'circle':
                for i in range(1, len(path)):
                    end_pt = path[i]
                    start_pt = path[i - 1]
                    pts = lerp_points(start_pt, end_pt, 1)

                    for p in pts:
                        circle = plt.Circle(p, 1, color='b', fill=False, linewidth=1)
                        plt.gca().add_patch(circle)
            elif self.geom == 'rectangle':
                for i in range(1, len(path)):
                    end_pt = path[i]
                    start_pt = path[i - 1]
                    pts = lerp_points(start_pt, end_pt, 1)
                    print(pts)

                    for p in pts:
                        print(p)
                        if len(p) == 3:
                            rect = plt.Rectangle((p[0] - 1.5, p[1] - (1.5 / 2)), 3, 1.5, angle=np.rad2deg(p[2]), color='b', fill=False, linewidth=1, rotation_point="center")
                        else:
                            rect = plt.Rectangle((p[0] - 1.5, p[1] - (1.5 / 2)), 3, 1.5, angle=0, color='b', fill=False, linewidth=1, rotation_point="center")
                        plt.gca().add_patch(rect)

        if rnd is not None:
            plt.plot(rnd[0], rnd[1], "^k")

        plt.plot(self.start.state[0], self.start.state[1], "xr")
        plt.plot(self.end.state[0], self.end.state[1], "xr")
        plt.axis("equal")
        plt.axis([-20, 20, -20, 20])
        plt.grid(True)
        plt.pause(0.01)


class Node():
    """
    RRT Node
    """

    def __init__(self, state):
        self.state = state
        self.cost = 0.0
        self.parent = None
        self.children = set()


"""
Q1.
iter = 100, N = 40
           RRT      RRT*
Cost:   55.659 |  35.588

Time:      0.02   | 0.60 Sec

Success:   40/40 | 40/40

"""

"""
Q2. Rigid body - circle
iter = 100, N = 40
           RRT      RRT*
Cost:   55.767 | 40.660

Time:      0.03   | 0.77 Sec

Success:   34/40 | 37/40

"""

"""
Q2. Rigid body - rectangle
iter = 100, N = 40
           RRT      RRT*
Cost:   57.175 | 42.220

Time:      0.675   | 18.73 Sec

Success:   28/40 | 23/40

"""


def calc_path_cost(path):
    path_cost = 0
    for i in range(1, len(path)):
        path_cost += dist(path[i], path[i - 1])
    return path_cost

def lerp_points(start, end, delta_distance):
    start = np.array(start, dtype=float)
    end = np.array(end, dtype=float)

    if len(start) == 2 and len(end) == 3:
        start = np.append(start, 0)

    if len(end) == 2 and len(start) == 3:
        end = np.append(end, 0)


    vec = end - start
    dist = np.linalg.norm(vec)

    if dist == 0:
        return np.array([start])

    direction = vec / dist
    t_values = np.arange(0, dist, delta_distance)
    points = start + np.outer(t_values, direction)

    # steps = len(points)
    # total_delta_angle = end[2] - start[2]
    # delta_angle = total_delta_angle / steps
    # angles = np.arange(start[2], end[2], delta_angle)
    # print(f"{points = }")
    # print(f"{angles = }")
    # print(pose)

    ret = np.vstack([points, end])
    # print(ret)

    return ret


def main():
    parser = argparse.ArgumentParser(description='CS 593-ROB - Assignment 1')
    parser.add_argument('-g', '--geom', default='point', choices=['point', 'circle', 'rectangle'], \
        help='the geometry of the robot. Choose from "point" (Question 1), "circle" (Question 2), or "rectangle" (Question 3). default: "point"')
    parser.add_argument('--alg', default='rrt', choices=['rrt', 'rrtstar'], \
        help='which path-finding algorithm to use. default: "rrt"')
    parser.add_argument('--iter', default=100, type=int, help='number of iterations to run')
    parser.add_argument('--blind', action='store_true', help='set to disable all graphs. Useful for running in a headless session')
    parser.add_argument('--fast', action='store_true', help='set to disable live animation. (the final results will still be shown in a graph). Useful for doing timing analysis')

    args = parser.parse_args()

    show_animation = not args.blind and not args.fast

    print("Starting planning algorithm '%s' with '%s' robot geometry"%(args.alg, args.geom))
    starttime = time.time()


    obstacleList = [
    (-15,0, 15.0, 5.0),
    (15,-10, 5.0, 10.0),
    (-10,8, 5.0, 15.0),
    (3,15, 10.0, 5.0),
    (-10,-10, 10.0, 5.0),
    (5,-5, 5.0, 5.0),
    ]

    start = [-10, -17]
    goal = [10, 10]
    dof=2

    rrt = RRT(start=start, goal=goal, randArea=[-20, 20], obstacleList=obstacleList, dof=dof, alg=args.alg, geom=args.geom, maxIter=args.iter)
    path = rrt.planning(animation=show_animation)

    endtime = time.time()

    if path is None:
        print("FAILED to find a path in %.2fsec"%(endtime - starttime))
    else:
        print("SUCCESS - found path of cost %.5f in %.2fsec"%(RRT.get_path_len(path), endtime - starttime))
    # Draw final path
    if not args.blind:
        rrt.draw_graph()
        plt.show()


if __name__ == '__main__':
    main()
