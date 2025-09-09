from __future__ import annotations
import json
import math
from typing import List

# Datum class.
class Datum():
    def __init__(self,
                 coords : tuple[int],
                 code   : str):
        self.coords = coords
        self.code   = code
    def to_json(self) -> dict:
        dict_repr = {'code':self.code,'coords':self.coords}
        return(dict_repr)

# Node Class
class NodeInternal():
    def  __init__(self,
                  splitindex : int,
                  splitvalue : float,
                  leftchild,
                  rightchild):
        self.splitindex = splitindex
        self.splitvalue = splitvalue
        self.leftchild  = leftchild
        self.rightchild = rightchild

# Leaf node class.
class NodeLeaf():
    def  __init__(self,
                  data : List[Datum]):
        self.data = data

# EKD class
class EKDtree():
    def  __init__(self,
                  splitmethod : str,
                  k           : int,
                  m           : int,
                  root        : NodeLeaf = None):
        self.k    = k
        self.m    = m
        self.splitmethod = splitmethod
        self.root = root

    # For the tree rooted at root, dump the tree to stringified JSON object and return.
    def dump(self) -> str:
        def _to_dict(node) -> dict:
            if isinstance(node,NodeLeaf):
                return {
                    "p": str([{'coords': datum.coords,'code': datum.code} for datum in node.data])
                }
            else:
                return {
                    "splitindex" : node.splitindex,
                    "splitvalue" : node.splitvalue,
                    "l"          : (_to_dict(node.leftchild)  if node.leftchild  is not None else None),
                    "r"          : (_to_dict(node.rightchild) if node.rightchild is not None else None)
                }
        if self.root is None:
            dict_repr = {}
        else:
            dict_repr = _to_dict(self.root)
        return json.dumps(dict_repr,indent=2)

    # Insert the Datum with the given code and coords into the tree.
    # The Datum with the given coords is guaranteed to not be in the tree.
    def insert(self,point:tuple[int],code:str):
        if self.root is None:
            self.root = NodeLeaf([Datum(point,code)])

        elif isinstance(self.root,NodeLeaf):
            self.root.data.append(Datum(point,code))

            if len(self.root.data) > self.m:
                self.root = EKDtree.split(self,self.root,-1)
        
        else:
            ptr = self.root
            parent = None
            while isinstance(ptr,NodeInternal):
                if point[ptr.splitindex] < ptr.splitvalue:
                    parent = ptr
                    ptr = ptr.leftchild
                else:
                    parent= ptr
                    ptr = ptr.rightchild

            if isinstance(ptr,NodeLeaf):
                ptr.data.append(Datum(point,code))
                if len(ptr.data) > self.m:
                    internal = EKDtree.split(self,ptr,parent.splitindex)
                    if parent.leftchild == ptr:
                        parent.leftchild = internal
                    else:
                        parent.rightchild = internal
            
    def split(self,leaf:NodeLeaf, parentsplitindex:int) -> NodeInternal:
        if self.splitmethod == "cycle":
            splitindex = (parentsplitindex + 1) % self.k

        if self.splitmethod == "spread":
            splitindex = -1
            maxspread = -1
            for i in range(self.k):
                max_dim = max(leaf.data, key=lambda datum: datum.coords[i])
                min_dim = min(leaf.data, key=lambda datum: datum.coords[i])
                spread = max_dim.coords[i] - min_dim.coords[i]
                if spread > maxspread:
                    maxspread = spread
                    splitindex = i
        sorted_leaf = sorted(leaf.data, key=lambda datum: datum.coords[splitindex])
        median = len(sorted_leaf) // 2
        if len(sorted_leaf) % 2 == 0:
            splitvalue = float((sorted_leaf[median-1].coords[splitindex] + sorted_leaf[median].coords[splitindex]) / 2)
        else:
            splitvalue = float(sorted_leaf[median].coords[splitindex])
        leftchild = NodeLeaf(sorted_leaf[:median])
        rightchild = NodeLeaf(sorted_leaf[median:])
        return NodeInternal(splitindex, splitvalue, leftchild, rightchild)

    # Delete the Datum with the given point from the tree.
    # The Datum with the given point is guaranteed to be in the tree.
    def delete(self,point:tuple[int]):
        ptr = self.root
        parent = None
        grandparent = None
        while isinstance(ptr,NodeInternal):
            if point[ptr.splitindex] < ptr.splitvalue:
                grandparent = parent
                parent = ptr
                ptr = ptr.leftchild
            else:
                grandparent = parent
                parent= ptr
                ptr = ptr.rightchild

        if isinstance(ptr,NodeLeaf):
            for i in ptr.data:
                if i.coords == point:
                    ptr.data.remove(i)
                    break
            
            if len(ptr.data) == 0:
                if parent == self.root:
                    if parent.leftchild == ptr:
                        self.root = parent.rightchild
                    else:
                        self.root = parent.leftchild
                else:
                    if parent.leftchild == ptr:
                        if grandparent.leftchild == parent:
                            grandparent.leftchild = parent.rightchild
                        else:
                            grandparent.rightchild = parent.rightchild
                    else:
                        if grandparent.leftchild == parent:
                            grandparent.leftchild = parent.leftchild
                        else:
                            grandparent.rightchild = parent.leftchild
                
    # Find the k nearest neighbors to the line.
    def knn(self,k:int,point:tuple[int]) -> str:
        # Use the strategy discussed in class and in the notes.
        # The list should be a list of elements of type Datum.
        # While recursing, count the number of leaf nodes visited while you construct the list.
        leaveschecked = 0
        knnlist = []

        def traverse(node):
            nonlocal leaveschecked, knnlist

            if isinstance(node, NodeLeaf):
                leaveschecked += 1
                knnlist = EKDtree.improve_knn(self, k, point, knnlist, node)

            elif isinstance(node, NodeInternal):
                left_bb = EKDtree.get_bb(self, node.leftchild)
                right_bb = EKDtree.get_bb(self, node.rightchild)
                dist_left = EKDtree.bb_distance(self, point, left_bb)
                dist_right = EKDtree.bb_distance(self, point, right_bb)

                if dist_left < dist_right or (dist_left == dist_right):
                    if len(knnlist) < k or dist_left <= EKDtree.furthest_distance(point, knnlist, k):
                        traverse(node.leftchild)

                    if len(knnlist) < k or dist_right <= EKDtree.furthest_distance(point, knnlist, k):
                        traverse(node.rightchild)
                else:
                    if len(knnlist) < k or dist_right <= EKDtree.furthest_distance(point, knnlist, k):
                        traverse(node.rightchild)

                    if len(knnlist) < k or dist_left <= EKDtree.furthest_distance(point, knnlist, k):
                        traverse(node.leftchild)

        traverse(self.root)

        # The following return line can probably be left alone unless you make changes in variable names.
        return(json.dumps({"leaveschecked":leaveschecked,"points":[datum.to_json() for datum in knnlist]},indent=2))

    def get_bb(self, node):
        min_coords = [float('inf')] * self.k
        max_coords = [-float('inf')] * self.k
        bb = []

        if isinstance(node,NodeLeaf):
            for datum in node.data:
                for i in range(self.k):
                    if datum.coords[i] < min_coords[i]:
                        min_coords[i] = datum.coords[i]
                    if datum.coords[i] > max_coords[i]:
                        max_coords[i] = datum.coords[i]
        else:
            left_bb = EKDtree.get_bb(self, node.leftchild)
            right_bb = EKDtree.get_bb(self, node.rightchild)
            for i in range(self.k):
                min_coords[i] = min(left_bb[i][0], right_bb[i][0])
                max_coords[i] = max(left_bb[i][1], right_bb[i][1])

        for i in range(self.k):
            bb.append([min_coords[i],max_coords[i]])
        return bb
    
    def bb_distance(self, point:tuple[int], bb):
        dist = 0
        for i in range(self.k):
            if point[i] < bb[i][0]:
                dist += (point[i] - bb[i][0]) ** 2
            elif point[i] > bb[i][1]:
                dist += (point[i] - bb[i][1]) ** 2
            else:
                dist += 0
        return dist
    
    def improve_knn(self, k:int, point:tuple[int], knnlist:List[Datum], ptr:NodeLeaf):
        for datum in ptr.data:
            datum_dist = EKDtree.calc_distance(point, datum.coords)
            if len(knnlist) < k:
                knnlist.append(datum)
                knnlist.sort(key=lambda x: (EKDtree.calc_distance(point, x.coords), datum.code))
            else:
                knn_dist = EKDtree.calc_distance(point, knnlist[-1].coords)
                if datum_dist < knn_dist or datum_dist == knn_dist and datum.code < knnlist[-1].code:
                    knnlist[-1] = datum
                    knnlist.sort(key=lambda x: (EKDtree.calc_distance(point, x.coords), datum.code))
        return knnlist
    
    def calc_distance(p1, p2):
        dist = 0
        for i in range(len(p1)):
            dist += (p1[i] - p2[i]) ** 2
        return dist
    
    def furthest_distance(point:tuple[int], knnlist:List[Datum], k:int) -> float:
        if len(knnlist) < k:
            return float('inf')
        return EKDtree.calc_distance(point, knnlist[-1].coords)
    
    # Find the k nearest neighbor chain starting with the point.
    def knnchain(self,k:int,point:tuple[int]) -> str:
        leaveschecked = 0
        knnchain = []

        def find_closest(exclude: List[Datum], target: tuple[int]) -> Datum:
            closest = None
            closest_dist = float('inf')

            def traverse(node):
                nonlocal closest, closest_dist, leaveschecked

                if isinstance(node, NodeLeaf):
                    leaveschecked += 1
                    for datum in node.data:
                        if datum not in exclude:  # Exclude points already in the chain
                            dist = EKDtree.calc_distance(target, datum.coords)
                            if dist < closest_dist or (dist == closest_dist and datum.code < closest.code):
                                closest = datum
                                closest_dist = dist
                elif isinstance(node, NodeInternal):
                    left_bb = EKDtree.get_bb(self, node.leftchild)
                    right_bb = EKDtree.get_bb(self, node.rightchild)
                    dist_left = EKDtree.bb_distance(self, target, left_bb)
                    dist_right = EKDtree.bb_distance(self, target, right_bb)

                    if dist_left < dist_right or (dist_left == dist_right):
                        if dist_left <= closest_dist:
                            traverse(node.leftchild)
                        if dist_right <= closest_dist:
                            traverse(node.rightchild)
                    else:
                        if dist_right <= closest_dist:
                            traverse(node.rightchild)
                        if dist_left <= closest_dist:
                            traverse(node.leftchild)

            traverse(self.root)
            return closest

        current_point = point
        for _ in range(k):
            closest_point = find_closest(knnchain, current_point)
            if closest_point is None:
                break  # No more points to add
            knnchain.append(closest_point)
            current_point = closest_point.coords
                        
        # The following return line can probably be left alone unless you make changes in variable names.
        return(json.dumps([datum.to_json() for datum in knnchain],indent=2))