#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# model.py
# Copyright (C) 2013 xent
# Project is distributed under the terms of the GNU General Public License v3.0

import copy
import math

import numpy as np


def angle(vector_a, vector_b):
    norm_vector_a = normalize(vector_a[0:3])
    norm_vector_b = normalize(vector_b[0:3])
    dot = np.dot(norm_vector_a, norm_vector_b)
    return math.acos(np.clip(dot, -1.0, 1.0))


def normalize(vector):
    length = np.linalg.norm(vector)
    return vector / length if length != 0.0 else vector


def tangent(vertex_a, vertex_b, tangent_a, tangent_b):
    div = tangent_a[1] * tangent_b[0] - tangent_a[0] * tangent_b[1]
    if div != 0.0:
        return (vertex_a[0:3] * -tangent_b[1] + vertex_b[0:3] * tangent_a[1]) / div
    return np.array([0.0, 0.0, 1.0])


def calc_bounding_box(vertices):
    if not vertices:
        return (np.zeros(3), np.zeros(3))
    bottom = top = vertices[0]
    for point in vertices:
        bottom = np.minimum(bottom, point)
        top = np.maximum(top, point)
    return (bottom, top)


def calc_center_point(vertices):
    center = np.zeros(3)
    if vertices:
        for point in vertices:
            center += point
        center /= len(vertices)
    return center


def calc_median_point(vertices):
    if not vertices:
        return np.zeros(3)
    bottom, top = calc_bounding_box(vertices)
    return (bottom + top) / 2.0


def create_model_view_matrix(eye, center, z_axis):
    forward = normalize(center - eye)
    side = np.cross(forward, normalize(z_axis))
    side = np.array([0.0, 1.0, 0.0]) if np.linalg.norm(side) == 0.0 else normalize(side)
    z_axis = normalize(np.cross(side, forward))

    result = np.array([
        [    1.0,     0.0,     0.0, 0.0],
        [    0.0,     1.0,     0.0, 0.0],
        [    0.0,     0.0,     1.0, 0.0],
        [-eye[0], -eye[1], -eye[2], 1.0]
    ])
    result = np.matmul(result,
        np.array([
            [side[0], z_axis[0], -forward[0], 0.0],
            [side[1], z_axis[1], -forward[1], 0.0],
            [side[2], z_axis[2], -forward[2], 0.0],
            [    0.0,       0.0,         0.0, 1.0]
        ])
    )
    return result


def create_perspective_matrix(aspect, rotation, distance):
    near, far = distance
    fov = math.radians(rotation) / 4.0
    height = 1.0 / math.tan(fov)
    width = height / aspect

    result = np.array([
        [width,    0.0,                                0.0,  0.0],
        [  0.0, height,                                0.0,  0.0],
        [  0.0,    0.0,       -(far + near) / (far - near), -1.0],
        [  0.0,    0.0, -(2.0 * far * near) / (far - near),  0.0]
    ])
    return result


def create_orthographic_matrix(area, distance):
    near, far = distance
    width, height = area

    result = np.array([
        [1.0 / width, 0.0, 0.0, 0.0],
        [0.0, 1.0 / height, 0.0, 0.0],
        [0.0, 0.0, -2.0 / (far - near), 0.0],
        [0.0, 0.0, -(far + near) / (far - near), 1.0]
    ])
    return result


def uv_wrap_planar(mesh, borders=None):
    if borders is None:
        borders = [
            [mesh.geo_vertices[0][0], mesh.geo_vertices[0][1]],
            [mesh.geo_vertices[0][0], mesh.geo_vertices[0][1]]
        ]

        for vert in mesh.geo_vertices:
            if vert[0] < borders[0][0]:
                borders[0][0] = vert[0]
            if vert[0] > borders[1][0]:
                borders[1][0] = vert[0]
            if vert[1] < borders[0][1]:
                borders[0][1] = vert[1]
            if vert[1] > borders[1][1]:
                borders[1][1] = vert[1]

    size = (borders[1][0] - borders[0][0], borders[1][1] - borders[0][1])
    for poly in mesh.geo_polygons:
        for index in poly:
            # pylint: disable=C0103
            u = (mesh.geo_vertices[index][0] - borders[0][0]) / size[0]
            v = (mesh.geo_vertices[index][1] - borders[0][1]) / size[1]
            mesh.tex_vertices.append(np.array([u, v]))
            # pylint: enable=C0103
        mesh.tex_polygons.append(poly)


def make_rotation_matrix(vector, rotation):
    cos, sin = math.cos(rotation), math.sin(rotation)

    a11 = cos + vector[0] * vector[0] * (1.0 - cos)
    a12 = vector[0] * vector[1] * (1.0 - cos) - vector[2] * sin
    a13 = vector[0] * vector[2] * (1.0 - cos) + vector[1] * sin
    a21 = vector[1] * vector[0] * (1.0 - cos) + vector[2] * sin
    a22 = cos + vector[1] * vector[1] * (1.0 - cos)
    a23 = vector[1] * vector[2] * (1.0 - cos) - vector[0] * sin
    a31 = vector[2] * vector[0] * (1.0 - cos) - vector[1] * sin
    a32 = vector[2] * vector[1] * (1.0 - cos) + vector[0] * sin
    a33 = cos + vector[2] * vector[2] * (1.0 - cos)

    # Column-major order
    matrix = np.array([
        [a11, a12, a13, 0.0],
        [a21, a22, a23, 0.0],
        [a31, a32, a33, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ])
    return matrix


def reset_allocator():
    Object.IDENT = 0
    Material.Color.IDENT = 0
    Material.Texture.IDENT = 0


def rpy_to_matrix(angles):
    # Roll
    cosr, sinr = math.cos(angles[0]), math.sin(angles[0])
    # Pitch
    cosp, sinp = math.cos(angles[1]), math.sin(angles[1])
    # Yaw
    cosy, siny = math.cos(angles[2]), math.sin(angles[2])

    # Column-major order
    yaw_matrix = np.array([
        [ cosy, -siny,   0.0, 0.0],
        [ siny,  cosy,   0.0, 0.0],
        [  0.0,   0.0,   1.0, 0.0],
        [  0.0,   0.0,   0.0, 1.0]
    ])
    pitch_matrix = np.array([
        [ cosp,   0.0,  sinp, 0.0],
        [  0.0,   1.0,   0.0, 0.0],
        [-sinp,   0.0,  cosp, 0.0],
        [  0.0,   0.0,   0.0, 1.0]
    ])
    roll_matrix = np.array([
        [  1.0,   0.0,   0.0, 0.0],
        [  0.0,  cosr, -sinr, 0.0],
        [  0.0,  sinr,  cosr, 0.0],
        [  0.0,   0.0,   0.0, 1.0]
    ])

    return np.matmul(yaw_matrix, np.matmul(pitch_matrix, roll_matrix))


def quaternion_to_matrix(quaternion):
    # pylint: disable=C0103
    xx = quaternion[1] * quaternion[1]
    xy = quaternion[1] * quaternion[2]
    xz = quaternion[1] * quaternion[3]
    xw = quaternion[1] * quaternion[0]
    yy = quaternion[2] * quaternion[2]
    yz = quaternion[2] * quaternion[3]
    yw = quaternion[2] * quaternion[0]
    zz = quaternion[3] * quaternion[3]
    zw = quaternion[3] * quaternion[0]

    m00 = 1.0 - 2.0 * (yy + zz)
    m01 =       2.0 * (xy - zw)
    m02 =       2.0 * (xz + yw)

    m10 =       2.0 * (xy + zw)
    m11 = 1.0 - 2.0 * (xx + zz)
    m12 =       2.0 * (yz - xw)

    m20 =       2.0 * (xz - yw)
    m21 =       2.0 * (yz + xw)
    m22 = 1.0 - 2.0 * (xx + yy)

    # Column-major order
    matrix = np.array([
        [m00, m01, m02, 0.0],
        [m10, m11, m12, 0.0],
        [m20, m21, m22, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ])
    # pylint: enable=C0103

    return matrix


def matrix_to_quaternion(matrix):
    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]

    # pylint: disable=C0103
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (matrix[2][1] - matrix[1][2]) / s
        y = (matrix[0][2] - matrix[2][0]) / s
        z = (matrix[1][0] - matrix[0][1]) / s
    elif matrix[0][0] > matrix[1][1] and matrix[0][0] > matrix[2][2]:
        s = math.sqrt(1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2]) * 2.0
        w = (matrix[2][1] - matrix[1][2]) / s
        x = 0.25 * s
        y = (matrix[0][1] + matrix[1][0]) / s
        z = (matrix[0][2] + matrix[2][0]) / s
    elif matrix[1][1] > matrix[2][2]:
        s = math.sqrt(1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2]) * 2.0
        w = (matrix[0][2] - matrix[2][0]) / s
        x = (matrix[0][1] + matrix[1][0]) / s
        y = 0.25 * s
        z = (matrix[1][2] + matrix[2][1]) / s
    else:
        s = math.sqrt(1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1]) * 2.0
        w = (matrix[1][0] - matrix[0][1]) / s
        x = (matrix[0][2] + matrix[2][0]) / s
        y = (matrix[1][2] + matrix[2][1]) / s
        z = 0.25 * s
    quaternion = np.array([w, x, y, z])
    # pylint: enable=C0103

    return quaternion

def slerp(q0, q1, t): # pylint: disable=C0103
    q0, q1 = normalize(q0), normalize(q1)
    dot = np.clip(np.sum(q0 * q1), -1.0, 1.0)

    if abs(dot) == 1.0:
        return q0
    if dot < 0.0:
        q1 = -q1
        dot = -dot

    theta0 = math.acos(dot)
    sin_theta0 = math.sin(theta0)
    theta = theta0 * t
    sin_theta = math.sin(theta)

    # pylint: disable=C0103
    s0 = math.cos(theta) - dot * sin_theta / sin_theta0
    s1 = sin_theta / sin_theta0
    # pylint: enable=C0103

    return (s0 * q0) + (s1 * q1)


class Material:

    class Color:
        IDENT = 0

        def __init__(self, name=None):
            self.diffuse = np.ones(3)
            self.ambient = np.zeros(3)
            self.specular = np.zeros(3)
            self.emissive = np.zeros(3)
            self.shininess = 0.0
            self.transparency = 0.0
            if name is None:
                self.ident = str(Material.Color.IDENT)
                Material.Color.IDENT += 1
            else:
                self.ident = name

        def __eq__(self, other):

            def eqv(vect1, vect2):
                return (
                    math.isclose(vect1[0], vect2[0])
                    and math.isclose(vect1[1], vect2[1])
                    and math.isclose(vect1[2], vect2[2])
                )

            if isinstance(other, Material.Color):
                return (
                    math.isclose(self.transparency, other.transparency)
                    and math.isclose(self.shininess, other.shininess)
                    and eqv(self.diffuse, other.diffuse)
                    and eqv(self.ambient, other.ambient)
                    and eqv(self.specular, other.specular)
                    and eqv(self.emissive, other.emissive)
                )
            return False

        def __ne__(self, other):
            return not self == other

        def __hash__(self):
            return hash((
                tuple(self.diffuse),
                tuple(self.ambient),
                tuple(self.specular),
                tuple(self.emissive),
                self.shininess,
                self.transparency
            ))


    class Texture:
        IDENT = 0

        def __init__(self, path, name=None):
            self.path = path
            if name is None:
                self.ident = str(Material.Texture.IDENT)
                Material.Texture.IDENT += 1
            else:
                self.ident = name

        def __eq__(self, other):
            if isinstance(other, Material.Texture):
                return self.path == other.path
            return False

        def __ne__(self, other):
            return not self == other

        def __hash__(self):
            return hash(tuple(self.path))

    def __init__(self, description=None, name=None):
        self.color = Material.Color(name)
        self.diffuse = None
        self.normal = None
        self.specular = None

        if description is not None:
            # TODO Textures
            if 'shininess' in description:
                self.color.shininess = float(description['shininess'])
            if 'transparency' in description:
                self.color.transparency = float(description['transparency'])
            if 'diffuse' in description:
                self.color.diffuse = Material.parse_color_code(description['diffuse'])
            if 'specular' in description:
                self.color.specular = Material.parse_color_code(description['specular'])
            if 'emissive' in description:
                self.color.emissive = Material.parse_color_code(description['emissive'])
            if 'ambient' in description:
                self.color.ambient = Material.parse_color_code(description['ambient'])

    def __eq__(self, other):
        if isinstance(other, Material):
            return (
                self.color == other.color
                and self.diffuse == other.diffuse
                and self.normal == other.normal
                and self.specular == other.specular
            )
        return False

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash((self.color, self.diffuse, self.normal, self.specular))

    @staticmethod
    def parse_color_code(color):
        if isinstance(color, str):
            # Parse as HTML color
            text = color.upper().replace('#', '').replace('0X', '')
            if len(text) != 6:
                raise ValueError()
            parts = [int(text[i * 2:(i + 1) * 2], 16) for i in range(3)]
            return np.array(parts) / 255

        # Parse as array
        if len(color) != 3:
            raise ValueError()
        return np.array(color)


class Object:
    POINTS, LINES, PATCHES = range(3)
    IDENT = 0

    def __init__(self, style, parent=None, name=None):
        self.transform = None
        self.parent = parent
        self.style = style
        self.rename(name)

    def translate(self, arg):
        if self.transform is None:
            self.transform = Transform()
        self.transform.translate(arg)

    def rotate(self, vector, rotation):
        if self.transform is None:
            self.transform = Transform()
        self.transform.rotate(vector, rotation)

    def scale(self, arg):
        if self.transform is None:
            self.transform = Transform()
        self.transform.scale(arg)

    def rename(self, name=None):
        if name is None:
            self.ident = str(Object.IDENT)
            Object.IDENT += 1
        else:
            self.ident = name


class Mesh(Object):

    class Appearance:

        def __init__(self, material):
            self.material = material if material is not None else Material()
            self.normals = False
            self.smooth = False
            self.solid = False
            self.wireframe = False

        def __eq__(self, other):
            if isinstance(other, Mesh.Appearance):
                return (
                    self.material == other.material
                    and self.normals == other.normals
                    and self.smooth == other.smooth
                    and self.solid == other.solid
                    and self.wireframe == other.wireframe
                )
            return False

        def __ne__(self, other):
            return not self == other

        def __hash__(self):
            return hash((self.material, self.normals, self.smooth, self.solid, self.wireframe))

    def __init__(self, parent=None, name=None, material=None):
        super().__init__(Object.PATCHES, parent, name)

        if self.parent is None:
            self.geo_vertices, self.geo_polygons = [], []
            self.tex_vertices, self.tex_polygons = [], []
            self.visual_appearance = Mesh.Appearance(material)

    def appearance(self):
        return self.parent.appearance() if self.parent is not None else self.visual_appearance

    def geometry(self):
        if self.parent is not None:
            return self.parent.geometry()
        return (self.geo_vertices, self.geo_polygons)

    def texture(self):
        if self.parent is not None:
            return self.parent.texture()
        return (self.tex_vertices, self.tex_polygons)

    def is_textured(self):
        if self.parent is None:
            return bool(self.tex_polygons) and len(self.geo_polygons) == len(self.tex_polygons)
        return self.parent.is_textured()

    def append(self, other):
        geo_count = len(self.geo_vertices)
        geo_vertices, geo_polygons = other.geometry()

        for entry in geo_polygons:
            self.geo_polygons.append([geo_count + vertex for vertex in entry])
        if other.transform is None:
            self.geo_vertices += geo_vertices
        else:
            self.geo_vertices += [other.transform.apply(vertex) for vertex in geo_vertices]

        tex_count = len(self.tex_vertices)
        tex_vertices, tex_polygons = other.texture()

        for entry in tex_polygons:
            self.tex_polygons.append([tex_count + vertex for vertex in entry])
        self.tex_vertices += tex_vertices

    def apply(self, transform=None):
        if transform is None:
            transform = self.transform
            self.transform = None
        if transform is not None:
            self.geo_vertices = [transform.apply(vertex) for vertex in self.geo_vertices]

    def detach_faces(self, regions):
        vertex_regions = []
        for box_top, box_bottom in regions:
            top = np.maximum(box_top, box_bottom)
            bottom = np.minimum(box_top, box_bottom)
            vertex_regions.append((top, bottom))

        detached_polygons = np.zeros(len(self.geo_polygons), dtype=bool)
        detached_vertices = np.zeros(len(self.geo_vertices), dtype=bool)
        index_from_position = []
        reindexed = np.zeros(len(self.geo_vertices), dtype=np.uint32)
        counter = 0

        # Create polygon array with detached polygons
        dst_polygons = []
        for i, polygon in enumerate(self.geo_polygons):
            detach = False
            for region in vertex_regions:
                inside = [Mesh.intersection(region, self.geo_vertices[i]) for i in polygon]
                if all(inside):
                    detach = True
                    break
            if detach:
                new_polygon = []
                for vertex in polygon:
                    if not detached_vertices[vertex]:
                        index_from_position.append(vertex)
                        reindexed[vertex] = counter
                        detached_vertices[vertex] = True
                        counter += 1
                    new_polygon.append(reindexed[vertex])
                dst_polygons.append(new_polygon)
                detached_polygons[i] = True

        # Create source polygon array without detached polygons
        src_polygons = []
        for i, polygon in enumerate(self.geo_polygons):
            if not detached_polygons[i]:
                src_polygons.append(copy.deepcopy(polygon))

        discarded_indices = np.zeros(len(self.geo_vertices), dtype=np.uint32)
        discarded_vertices = self.optimize_unused_vertices(src_polygons, len(self.geo_vertices))
        src_vertices = []

        # Create new vertex array without detached vertices
        counter = 0
        for i, discarded in enumerate(discarded_vertices):
            if not discarded:
                src_vertices.append(self.geo_vertices[i])
                discarded_indices[i] = counter
                counter += 1

        # Reindex source polygons
        for polygon in src_polygons:
            for i, vertex in enumerate(polygon):
                polygon[i] = discarded_indices[vertex]

        # Create new vertex array with detached vertices
        dst_vertices = []
        for i in index_from_position:
            dst_vertices.append(self.geo_vertices[i])

        self.geo_vertices = src_vertices
        self.geo_polygons = src_polygons

        # TODO Textures
        mesh = Mesh()
        mesh.geo_vertices = dst_vertices
        mesh.geo_polygons = dst_polygons

        return mesh

    def find_vertices(self, regions, include=True):
        vertex_regions = []
        for box_top, box_bottom in regions:
            top = np.maximum(box_top, box_bottom)
            bottom = np.minimum(box_top, box_bottom)
            vertex_regions.append((top, bottom))

        vertices = {}
        for i, vertex in enumerate(self.geo_vertices):
            intersections = [Mesh.intersection(region, vertex) for region in vertex_regions]
            if include:
                if any(intersections):
                    vertices[i] = vertex
            else:
                if not any(intersections):
                    vertices[i] = vertex

        return vertices

    def optimize(self, tolerance=1e-9):
        if self.parent is not None:
            return

        discarded = self.optimize_unused_vertices(self.geo_polygons, len(self.geo_vertices))
        reindexed = np.zeros(len(self.geo_vertices), dtype=np.uint32)
        counter = 0

        # Find duplicate vertices
        for i, origin in enumerate(self.geo_vertices):
            if not discarded[i]:
                for j in range(i + 1, len(self.geo_vertices)):
                    if not discarded[j] and Mesh.isclose(origin, self.geo_vertices[j], tolerance):
                        reindexed[j] = counter
                        discarded[j] = True
                reindexed[i] = counter
                counter += 1

        # Create new array without duplicate vertices
        opt_vertices = []
        for i, vertex in enumerate(self.geo_vertices):
            if not discarded[i]:
                opt_vertices.append(vertex)

        # Reindex polygons
        opt_polygons = copy.deepcopy(self.geo_polygons)
        for polygon in opt_polygons:
            for i, vertex in enumerate(polygon):
                polygon[i] = reindexed[vertex]
        Mesh.optimize_broken_polygons(opt_polygons)

        # TODO Textures
        self.geo_vertices = opt_vertices
        self.geo_polygons = opt_polygons

    @staticmethod
    def intersection(region, point, tolerance=1e-9):
        # Check whether the point is within the region
        top = region[0] + tolerance
        bottom = region[1] - tolerance

        return (
            bottom[0] <= point[0] <= top[0]
            and bottom[1] <= point[1] <= top[1]
            and bottom[2] <= point[2] <= top[2]
        )

    @staticmethod
    def isclose(vector_a, vector_b, tolerance=1e-9):
        return (
            abs(vector_a[0] - vector_b[0]) <= tolerance
            and abs(vector_a[1] - vector_b[1]) <= tolerance
            and abs(vector_a[2] - vector_b[2]) <= tolerance
        )

    @staticmethod
    def optimize_broken_polygons(polygons):
        for i in range(len(polygons) - 1, -1, -1):
            poly = polygons[i]
            if len(set(poly)) < 3:
                del polygons[i]

    @staticmethod
    def optimize_unused_vertices(polygons, vertex_count):
        discarded = np.ones(vertex_count, dtype=bool)
        for polygon in polygons:
            for vertex in polygon:
                discarded[vertex] = False
        return discarded

    @staticmethod
    def triangulate(patch):
        if len(patch) < 3:
            raise ValueError('not enough vertices')

        if len(patch) < 5:
            return [patch]
        return [[patch[0], patch[i], patch[i + 1]] for i in range(1, len(patch) - 1)]


class AttributedMesh(Mesh):

    def __init__(self, parent=None, name=None, material=None, regions=None):
        super().__init__(parent, name, material)

        self.regions = []
        if regions is not None:
            for box_top, box_bottom, key in regions:
                if key == 0:
                    # Key 0 is a default key for unattributed vertices
                    raise KeyError()
                top = np.maximum(box_top, box_bottom)
                bottom = np.minimum(box_top, box_bottom)
                self.regions.append((key, (top, bottom)))
        self.attributes = []

    def associate_vertices(self):
        self.attributes = [0] * len(self.geo_vertices)
        for key, region in self.regions:
            for i, value in enumerate(self.geo_vertices):
                if Mesh.intersection(region, value):
                    self.attributes[i] = key

    def apply_transform(self, transforms):
        if len(self.geo_vertices) > len(self.attributes):
            raise ValueError()

        default_transform = transforms[0] if 0 in transforms else Transform()

        for i, value in enumerate(self.geo_vertices):
            if self.attributes[i] in transforms:
                self.geo_vertices[i] = transforms[self.attributes[i]].apply(value)
            else:
                self.geo_vertices[i] = default_transform.apply(value)

    def append(self, other):
        # TODO Optimize
        Mesh.append(self, other)
        self.associate_vertices()


class LineArray(Object):

    class Appearance:

        def __init__(self, material):
            self.material = material if material is not None else Material()

    def __init__(self, parent=None, name=None, material=None):
        super().__init__(Object.LINES, parent, name)

        if self.parent is None:
            self.geo_vertices, self.geo_polygons = [], []
            self.visual_appearance = LineArray.Appearance(material)

    def appearance(self):
        return self.parent.appearance() if self.parent is not None else self.visual_appearance

    def geometry(self):
        if self.parent is not None:
            return self.parent.geometry()
        return (self.geo_vertices, self.geo_polygons)

    def append(self, other):
        geo_count = len(self.geo_vertices)
        geo_vertices, geo_polygons = other.geometry()

        for entry in geo_polygons:
            self.geo_polygons.append([geo_count + vertex for vertex in entry])

        if other.transform is None:
            self.geo_vertices += geo_vertices
        else:
            self.geo_vertices += [other.transform.apply(vertex) for vertex in geo_vertices]

    def from_points(self, points):
        if len(points) < 2:
            return

        count = len(self.geo_vertices)
        for i, point in enumerate(points[:-1]):
            self.geo_vertices.append(point)
            self.geo_polygons.append([count + i, count + i + 1])
        self.geo_vertices.append(points[-1])

    def optimize(self):
        pass # TODO Optimize


class Transform:

    def __init__(self, matrix=None, quaternion=None):
        if matrix is not None:
            self.matrix = matrix
        elif quaternion is not None:
            self.matrix = quaternion_to_matrix(quaternion)
        else:
            self.matrix = np.identity(4)

    def translate(self, pos):
        # Column-major order
        matrix = np.array([
            [0.0, 0.0, 0.0, pos[0]],
            [0.0, 0.0, 0.0, pos[1]],
            [0.0, 0.0, 0.0, pos[2]],
            [0.0, 0.0, 0.0,    0.0]
        ])
        self.matrix = self.matrix + matrix

    def rotate(self, vector, rotation):
        matrix = make_rotation_matrix(vector, rotation)
        self.matrix = np.matmul(self.matrix, matrix)

    def scale(self, scale):
        matrix = np.array([
            [scale[0],      0.0,      0.0, 0.0],
            [     0.0, scale[1],      0.0, 0.0],
            [     0.0,      0.0, scale[2], 0.0],
            [     0.0,      0.0,      0.0, 1.0]
        ])
        self.matrix = np.matmul(self.matrix, matrix)

    def apply(self, vertex):
        return np.matmul(self.matrix, np.array([*vertex, 1.0]))[0:3]

    def quaternion(self):
        return matrix_to_quaternion(self.matrix)

    def __mul__(self, other):
        transform = Transform()
        transform.matrix = np.matmul(self.matrix, other.matrix)
        return transform
