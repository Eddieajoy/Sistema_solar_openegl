#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, math, ctypes, time, os
import numpy as np
import pygame as pg
from pygame.locals import DOUBLEBUF, OPENGL
from OpenGL.GL import *
from OpenGL.GL.shaders import compileShader, compileProgram

# --------------- utils -----------------
def load_text(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def perspective(fovy, aspect, znear, zfar):
    f = 1.0 / math.tan(fovy / 2.0)
    M = np.zeros((4,4), dtype=np.float32)
    M[0,0] = f / aspect
    M[1,1] = f
    M[2,2] = (zfar + znear) / (znear - zfar)
    M[2,3] = (2 * zfar * znear) / (znear - zfar)
    M[3,2] = -1.0
    return M

def lookAt(eye, center, up):
    f = center - eye
    f = f / np.linalg.norm(f)
    u = up / np.linalg.norm(up)
    s = np.cross(f, u); s = s / np.linalg.norm(s)
    u2 = np.cross(s, f)

    M = np.eye(4, dtype=np.float32)
    M[0,0:3] = s
    M[1,0:3] = u2
    M[2,0:3] = -f
    T = np.eye(4, dtype=np.float32)
    T[0,3], T[1,3], T[2,3] = -eye[0], -eye[1], -eye[2]
    return M @ T

def ortho(l, r, b, t, n, f):
    M = np.zeros((4,4), dtype=np.float32)
    M[0,0] = 2.0/(r-l)
    M[1,1] = 2.0/(t-b)
    M[2,2] = -2.0/(f-n)
    M[0,3] = -(r+l)/(r-l)
    M[1,3] = -(t+b)/(t-b)
    M[2,3] = -(f+n)/(f-n)
    M[3,3] = 1.0
    return M

# --------------- textures -----------------
def gl_upload_texture(img_rgba):
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    h, w, _ = img_rgba.shape
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, img_rgba)
    glGenerateMipmap(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex

def load_texture_file(path):
    try:
        surf = pg.image.load(path).convert_alpha()
        arr = pg.surfarray.pixels3d(surf).copy()
        arr = np.transpose(arr, (1,0,2))
        a = None
        if surf.get_bitsize() == 32:
            a = pg.surfarray.pixels_alpha(surf).copy()
            a = np.transpose(a, (1,0))
        if a is None:
            alpha = np.ones((arr.shape[0], arr.shape[1], 1), dtype=np.uint8) * 255
        else:
            alpha = a.reshape((arr.shape[0], arr.shape[1], 1))
        rgba = np.concatenate([arr, alpha], axis=2).astype(np.uint8)
        return gl_upload_texture(rgba)
    except Exception as ex:
        print(f"[WARN] No se pudo cargar {path}: {ex}")
        return None

def make_noise_rgba(w, h, base_rgb):
    rng = np.random.default_rng(1337)
    noise = rng.integers(-20, 20, size=(h, w, 3), dtype=np.int16)
    base = np.ones((h, w, 3), dtype=np.int16) * np.array(base_rgb, dtype=np.int16)
    rgb = np.clip(base + noise, 0, 255).astype(np.uint8)
    a = np.ones((h, w, 1), dtype=np.uint8) * 255
    return np.concatenate([rgb, a], axis=2)

def make_bands_rgba(w, h, colors):
    img = np.zeros((h, w, 4), dtype=np.uint8)
    for y in range(h):
        t = y / float(h)
        band = int(t * len(colors)); band = min(band, len(colors)-1)
        img[y,:,:3] = colors[band]; img[y,:,3] = 255
    return img

def make_ring_rgba(size=1024, r_in=0.55, r_out=0.95):
    img = np.zeros((size, size, 4), dtype=np.uint8)
    cx = cy = size/2.0
    for y in range(size):
        for x in range(size):
            dx = (x - cx) / (size/2.0)
            dy = (y - cy) / (size/2.0)
            r = math.sqrt(dx*dx + dy*dy)
            if r_in < r < r_out:
                band = int((r - r_in)/(r_out - r_in) * 50)
                val = 160 + ((band % 2) * 50)
                img[y,x,:3] = (val, val-30, val-60)
                img[y,x,  3] = 255
            else:
                img[y,x,  3] = 0
    return img

def create_texture_from_array(arr_rgba):
    return gl_upload_texture(arr_rgba)

# --------------- geometry -----------------
def generate_uv_sphere(segments=64, rings=48, radius=1.0):
    verts=[]; norms=[]; uvs=[]; indices=[]
    for y in range(rings+1):
        v = y / rings
        th = v * math.pi
        st, ct = math.sin(th), math.cos(th)
        for x in range(segments+1):
            u = x / segments
            ph = u * 2.0 * math.pi
            sp, cp = math.sin(ph), math.cos(ph)
            nx, ny, nz = cp*st, ct, sp*st
            verts.append([radius*nx, radius*ny, radius*nz])
            norms.append([nx, ny, nz])
            uvs.append([u, 1.0 - v])
    for y in range(rings):
        for x in range(segments):
            i0 = y*(segments+1)+x; i1 = i0+1
            i2 = i0+(segments+1);  i3 = i2+1
            indices += [i0,i2,i1, i1,i2,i3]
    return (np.array(verts, np.float32),
            np.array(norms, np.float32),
            np.array(uvs, np.float32),
            np.array(indices, np.uint32))

def generate_orbit_vertices(radius=5.0, segments=256):
    pts = []
    for i in range(segments):
        a = (i/segments)*2.0*math.pi
        pts.append([math.cos(a)*radius, 0.0, math.sin(a)*radius])
    return np.array(pts, dtype=np.float32)

def generate_ring(inner=1.5, outer=2.5, segments=256):
    verts=[]; uvs=[]; indices=[]
    for i in range(segments+1):
        a = (i/segments)*2.0*math.pi
        c, s = math.cos(a), math.sin(a)
        verts.append([inner*c, 0.0, inner*s]); uvs.append([i/segments, 0.0])
        verts.append([outer*c, 0.0, outer*s]); uvs.append([i/segments, 1.0])
    for i in range(segments):
        i0 = 2*i; i1 = i0+1; i2 = i0+2; i3 = i0+3
        indices += [i0,i2,i1, i1,i2,i3]
    return (np.array(verts, np.float32),
            np.array(uvs, np.float32),
            np.array(indices, np.uint32))

# --------------- GL helpers -----------------
class Mesh:
    def __init__(self, verts, norms, uvs, indices):
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        self.nbo = glGenBuffers(1)
        self.tbo = glGenBuffers(1)
        self.ebo = glGenBuffers(1)
        self.count = indices.size

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,0,ctypes.c_void_p(0))

        glBindBuffer(GL_ARRAY_BUFFER, self.nbo)
        glBufferData(GL_ARRAY_BUFFER, norms.nbytes, norms, GL_STATIC_DRAW)
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1,3,GL_FLOAT,GL_FALSE,0,ctypes.c_void_p(0))

        glBindBuffer(GL_ARRAY_BUFFER, self.tbo)
        glBufferData(GL_ARRAY_BUFFER, uvs.nbytes, uvs, GL_STATIC_DRAW)
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(2,2,GL_FLOAT,GL_FALSE,0,ctypes.c_void_p(0))

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
        glBindVertexArray(0)

    def draw(self):
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.count, GL_UNSIGNED_INT, ctypes.c_void_p(0))
        glBindVertexArray(0)

class RingMesh:
    def __init__(self, verts, uvs, indices):
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        self.tbo = glGenBuffers(1)
        self.ebo = glGenBuffers(1)
        self.count = indices.size

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,0,ctypes.c_void_p(0))

        glBindBuffer(GL_ARRAY_BUFFER, self.tbo)
        glBufferData(GL_ARRAY_BUFFER, uvs.nbytes, uvs, GL_STATIC_DRAW)
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(2,2,GL_FLOAT,GL_FALSE,0,ctypes.c_void_p(0))

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
        glBindVertexArray(0)

    def draw(self):
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.count, GL_UNSIGNED_INT, ctypes.c_void_p(0))
        glBindVertexArray(0)

class LineLoop:
    def __init__(self, pts):
        self.count = pts.shape[0]
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, pts.nbytes, pts, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,0,ctypes.c_void_p(0))
        glBindVertexArray(0)

    def draw(self):
        glBindVertexArray(self.vao)
        glDrawArrays(GL_LINE_LOOP, 0, self.count)
        glBindVertexArray(0)

# --------------- Starfield -----------------
class Stars:
    def __init__(self, n=3000, R=500.0):
        rng = np.random.default_rng(7)
        pts = []
        for _ in range(n):
            v = rng.normal(size=3); v = v/np.linalg.norm(v)
            pts.append(v * R)
        self.count = len(pts)
        self.vao = glGenVertexArrays(1); self.vbo = glGenBuffers(1)
        glBindVertexArray(self.vao)
        arr = np.array(pts, np.float32)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, arr.nbytes, arr, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, ctypes.c_void_p(0))
        glBindVertexArray(0)

    def draw(self):
        glBindVertexArray(self.vao)
        glDrawArrays(GL_POINTS, 0, self.count)
        glBindVertexArray(0)

# --------------- scene -----------------
class Planet:
    def __init__(self, name, radius_world, orbit_radius, orbit_speed, rot_speed, texture, emissive=False, parent=None, info=None):
        self.name = name
        self.radius = radius_world
        self.orbit_radius = orbit_radius
        self.orbit_speed = orbit_speed
        self.rot_speed = rot_speed
        self.texture = texture
        self.emissive = emissive
        self.parent = parent
        self.info = info or {}
        self.angle_orbit = 0.0
        self.angle_self  = 0.0

    def update(self, dt):
        self.angle_orbit += self.orbit_speed * dt
        self.angle_self  += self.rot_speed * dt

    def world_position(self):
        base = np.array([0.0,0.0,0.0], dtype=np.float32)
        if self.parent is not None:
            base = self.parent.world_position()
        x = math.cos(self.angle_orbit) * self.orbit_radius
        z = math.sin(self.angle_orbit) * self.orbit_radius
        return base + np.array([x,0.0,z], dtype=np.float32)

    def model_matrix(self):
        pos = self.world_position()
        S = np.eye(4, dtype=np.float32)
        S[0,0] = S[1,1] = S[2,2] = self.radius
        Ry = np.eye(4, dtype=np.float32)
        c, s = math.cos(self.angle_self), math.sin(self.angle_self)
        Ry[0,0]=c; Ry[0,2]=s; Ry[2,0]=-s; Ry[2,2]=c
        T = np.eye(4, dtype=np.float32)
        T[0,3],T[1,3],T[2,3]=pos[0],pos[1],pos[2]
        return T @ Ry @ S

# --------------- camera -----------------
class OrbitCamera:
    def __init__(self):
        self.target = np.array([0.0,0.0,0.0], dtype=np.float32)
        self.radius = 26.0
        self.yaw = math.radians(40.0)
        self.pitch = math.radians(20.0)
        self.min_radius = 4.0
        self.max_radius = 400.0
        self.sensitivity = 0.005
        self.zoomFocus = None          # foco puntual
        self.follow_target = None      # (planet, dist) para seguir

    def handle_event(self, e):
        if e.type == pg.MOUSEBUTTONDOWN:
            if e.button == 4: self.radius = max(self.min_radius, self.radius*0.9)
            elif e.button == 5: self.radius = min(self.max_radius, self.radius*1.1)
        elif e.type == pg.MOUSEMOTION:
            if pg.mouse.get_pressed(num_buttons=3)[2]:
                dx, dy = e.rel
                self.yaw   += dx*self.sensitivity
                self.pitch += -dy*self.sensitivity
                self.pitch  = max(-math.pi/2+0.01, min(math.pi/2-0.01, self.pitch))

    def set_focus(self, target_pos, dist):
        self.zoomFocus = (np.array(target_pos, dtype=np.float32), dist)
        self.follow_target = None

    def set_follow_target(self, planet, dist=None):
        """Sigue al planeta (dist None -> 3x radio + 1)."""
        self.follow_target = (planet, dist)
        self.zoomFocus = None

    def clear_follow(self):
        self.follow_target = None

    def update(self):
        if self.follow_target is not None:
            p, dist = self.follow_target
            self.target = p.world_position()
            self.radius = (max(self.min_radius, p.radius*3.0 + 1.0)
                           if dist is None else dist)
        elif self.zoomFocus is not None:
            self.target = self.zoomFocus[0]
            self.radius = self.zoomFocus[1]

    def position(self):
        x = self.target[0] + self.radius*math.cos(self.pitch)*math.cos(self.yaw)
        y = self.target[1] + self.radius*math.sin(self.pitch)
        z = self.target[2] + self.radius*math.cos(self.pitch)*math.sin(self.yaw)
        return np.array([x,y,z], dtype=np.float32)

# --------------- picking -----------------
def screen_ray(mouse_x, mouse_y, width, height, proj, view):
    x = (2.0*mouse_x)/width - 1.0
    y = 1.0 - (2.0*mouse_y)/height
    ndc_far = np.array([x,y,1.0,1.0], dtype=np.float32)
    invProj = np.linalg.inv(proj); invView = np.linalg.inv(view)
    view_coords = invProj @ ndc_far
    view_coords = np.array([view_coords[0], view_coords[1], 1.0, 0.0], dtype=np.float32)
    world_dir = invView @ view_coords
    dir3 = world_dir[:3]; dir3 = dir3/np.linalg.norm(dir3)
    return dir3

def ray_sphere_intersect(ray_o, ray_d, center, radius):
    oc = ray_o - center
    b = np.dot(oc, ray_d)
    c = np.dot(oc, oc) - radius*radius
    disc = b*b - c
    if disc < 0: return None
    t = -b - math.sqrt(disc)
    if t < 0:
        t = -b + math.sqrt(disc)
        if t < 0: return None
    return t

def world_to_screen(pos, view, proj, W, H):
    v4 = np.array([pos[0], pos[1], pos[2], 1.0], dtype=np.float32)
    clip = proj @ (view @ v4)
    w = clip[3]
    if w <= 0: return None
    ndc = clip[:3] / w
    if not (-1 <= ndc[0] <= 1 and -1 <= ndc[1] <= 1): return None
    x = int((ndc[0] * 0.5 + 0.5) * W)
    y = int((1.0 - (ndc[1] * 0.5 + 0.5)) * H)
    return x, y, ndc[2]

# --------------- main -----------------
def main():
    pg.init()
    pg.display.gl_set_attribute(pg.GL_CONTEXT_MAJOR_VERSION, 3)
    pg.display.gl_set_attribute(pg.GL_CONTEXT_MINOR_VERSION, 3)
    pg.display.gl_set_attribute(pg.GL_CONTEXT_PROFILE_MASK, pg.GL_CONTEXT_PROFILE_CORE)
    pg.display.gl_set_attribute(pg.GL_DOUBLEBUFFER, 1)

    W, H = 1600, 900
    screen = pg.display.set_mode((W,H), DOUBLEBUF | OPENGL)
    pg.display.set_caption("Sistema Solar HD - PyOpenGL")

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_CULL_FACE); glCullFace(GL_BACK)
    glClearColor(0.01,0.01,0.03,1.0)

    # Shaders
    planet_prog = compileProgram(
        compileShader(load_text("shaders/planet.vert"), GL_VERTEX_SHADER),
        compileShader(load_text("shaders/planet.frag"), GL_FRAGMENT_SHADER)
    )
    depth_prog = compileProgram(
        compileShader(load_text("shaders/depth.vert"), GL_VERTEX_SHADER),
        compileShader(load_text("shaders/depth.frag"), GL_FRAGMENT_SHADER)
    )
    color_prog = compileProgram(
        compileShader(load_text("shaders/color.vert"), GL_VERTEX_SHADER),
        compileShader(load_text("shaders/color.frag"), GL_FRAGMENT_SHADER)
    )
    ring_prog = compileProgram(
        compileShader(load_text("shaders/ring.vert"), GL_VERTEX_SHADER),
        compileShader(load_text("shaders/ring.frag"), GL_FRAGMENT_SHADER)
    )

    # Samplers once
    glUseProgram(planet_prog)
    glUniform1i(glGetUniformLocation(planet_prog, "diffuseMap"), 0)
    glUniform1i(glGetUniformLocation(planet_prog, "shadowMap"), 1)
    glUseProgram(ring_prog)
    glUniform1i(glGetUniformLocation(ring_prog, "diffuseMap"), 0)
    glUseProgram(0)

    # Meshes
    s_verts, s_norms, s_uvs, s_idx = generate_uv_sphere()
    sphere = Mesh(s_verts, s_norms, s_uvs, s_idx)

    # Estrellas
    stars = Stars(n=3000, R=500.0)

    # Orbits dict
    orbits = {}

    # Texturas (archivo o fallback)
    def file_or_fallback(filename, fallback_rgba):
        path = os.path.join("assets","textures",filename)
        tex = load_texture_file(path) if os.path.exists(path) else None
        if tex is None: tex = create_texture_from_array(fallback_rgba)
        return tex

    tex_mercury = file_or_fallback("mercury.jpg", make_noise_rgba(1024,1024,(130,120,110)))
    tex_venus   = file_or_fallback("venus.jpg",   make_bands_rgba(1024,1024,[(210,140,60)]*6))
    tex_earth   = file_or_fallback("earth.jpg",   make_noise_rgba(1024,1024,(50,100,180)))
    tex_moon    = file_or_fallback("moon.jpg",    make_noise_rgba(1024,1024,(170,170,170)))
    tex_mars    = file_or_fallback("mars.jpg",    make_noise_rgba(1024,1024,(180,70,40)))
    tex_jupiter = file_or_fallback("jupiter.jpg", make_bands_rgba(2048,1024,[(180,150,120),(200,170,140),(170,140,110),(200,170,140),(180,150,120)]*10))
    tex_saturn  = file_or_fallback("saturn.jpg",  make_bands_rgba(2048,1024,[(210,190,150),(190,170,130),(220,200,160),(190,170,130)]*10))
    tex_uranus  = file_or_fallback("uranus.jpg",  make_bands_rgba(1024,1024,[(160,200,210)]*6))
    tex_neptune = file_or_fallback("neptune.jpg", make_bands_rgba(1024,1024,[(60,90,200)]*6))
    def make_sun(w=1024,h=1024):
        img = np.zeros((h,w,4), dtype=np.uint8)
        cx,cy = w/2.0,h/2.0
        for y in range(h):
            for x in range(w):
                dx = x-cx; dy=y-cy
                d = math.sqrt(dx*dx+dy*dy)/(min(w,h)/2.0)
                t = max(0.0, 1.0 - d)
                r = int(255*(0.85+0.15*t))
                g = int(220*(0.6+0.4*t))
                b = int(80 *(0.5+0.5*t))
                img[y,x] = (r,g,b,255)
        return img
    tex_sun = file_or_fallback("sun.jpg", make_sun())
    tex_ring = file_or_fallback("saturn_ring.png", make_ring_rgba(1024, 0.55, 0.95))

    # Planetas
    sun    = Planet("Sol",     2.8,  0.0, 0.0,  0.2, tex_sun,  emissive=True)
    merc   = Planet("Mercurio",0.38, 4.0, 0.8,  1.2, tex_mercury, parent=sun, info={"Radio (km)": 2440, "Temp media (°C)": 167})
    venus  = Planet("Venus",   0.95, 6.0, 0.6,  0.6, tex_venus,   parent=sun, info={"Radio (km)": 6052, "Temp media (°C)": 464})
    earth  = Planet("Tierra",  1.00, 8.0, 0.5,  1.0, tex_earth,   parent=sun, info={"Radio (km)": 6371, "Temp media (°C)": 15})
    moon   = Planet("Luna",    0.27, 1.8, 1.6,  0.3, tex_moon,    parent=earth, info={"Radio (km)": 1737, "Temp media (°C)": -20})
    mars   = Planet("Marte",   0.53,10.0,0.45, 0.9, tex_mars,     parent=sun, info={"Radio (km)": 3389, "Temp media (°C)": -63})
    jup    = Planet("Júpiter", 1.90,14.0,0.25, 1.5, tex_jupiter,  parent=sun, info={"Radio (km)": 69911, "Temp media (°C)": -110})
    sat    = Planet("Saturno", 1.70,18.0,0.20, 1.3, tex_saturn,   parent=sun, info={"Radio (km)": 58232, "Temp media (°C)": -140})
    ura    = Planet("Urano",   1.20,22.0,0.15, 1.2, tex_uranus,   parent=sun, info={"Radio (km)": 25362, "Temp media (°C)": -195})
    nep    = Planet("Neptuno", 1.20,26.0,0.12, 1.2, tex_neptune,  parent=sun, info={"Radio (km)": 24622, "Temp media (°C)": -200})
    planets = [sun, merc, venus, earth, moon, mars, jup, sat, ura, nep]

    # Órbitas
    orbits = {p.name: LineLoop(generate_orbit_vertices(radius=p.orbit_radius, segments=256))
              for p in [merc, venus, earth, mars, jup, sat, ura, nep]}
    moon_orbit = LineLoop(generate_orbit_vertices(radius=moon.orbit_radius, segments=128))

    # Anillo de Saturno
    r_verts, r_uvs, r_idx = generate_ring(inner=sat.radius*1.4, outer=sat.radius*2.2, segments=256)
    ring = RingMesh(r_verts, r_uvs, r_idx)

    # Cámara & sombras
    cam = OrbitCamera()
    class ShadowMap:
        def __init__(self, size=2048):
            self.size=size
            self.fbo = glGenFramebuffers(1)
            self.depthTex = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, self.depthTex)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, size, size, 0, GL_DEPTH_COMPONENT, GL_FLOAT, None)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glBindTexture(GL_TEXTURE_2D, 0)
            glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, self.depthTex, 0)
            glDrawBuffer(GL_NONE); glReadBuffer(GL_NONE)
            assert glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
    shadow = ShadowMap(1024)

    light_dir_world = np.array([0.6, 1.0, 0.5], dtype=np.float32)
    light_dir_world = light_dir_world/np.linalg.norm(light_dir_world)
    light_color = np.array([1.0,1.0,1.0], dtype=np.float32)

    proj = perspective(math.radians(60.0), W/float(H), 0.1, 600.0)
    clock = pg.time.Clock()
    font = pg.font.SysFont("consolas", 18)
    title_font = pg.font.SysFont("consolas", 20, bold=True)

    running=True; paused=False; time_scale=1.0
    selected=None

    def render_scene(program, with_textures=True, draw_orbits=False, draw_rings=False, draw_stars=False):
        glUseProgram(program)
        loc_view = glGetUniformLocation(program,"view")
        loc_proj = glGetUniformLocation(program,"projection")
        glUniformMatrix4fv(loc_proj,1,GL_FALSE,proj.T)
        view = lookAt(cam.position(), cam.target, np.array([0.0,1.0,0.0], np.float32))
        glUniformMatrix4fv(loc_view,1,GL_FALSE,view.T)

        # Estrellas al fondo
        if draw_stars:
            glUseProgram(color_prog)
            u_v = glGetUniformLocation(color_prog,"view")
            u_p = glGetUniformLocation(color_prog,"projection")
            u_m = glGetUniformLocation(color_prog,"model")
            u_c = glGetUniformLocation(color_prog,"color")
            glUniformMatrix4fv(u_p,1,GL_FALSE,proj.T)
            glUniformMatrix4fv(u_v,1,GL_FALSE,view.T)
            Mstars = np.eye(4, dtype=np.float32)
            glUniformMatrix4fv(u_m,1,GL_FALSE,Mstars.T)
            glUniform3f(u_c, 0.9, 0.9, 1.0)
            glDisable(GL_DEPTH_TEST)
            glPointSize(2.0)
            stars.draw()
            glEnable(GL_DEPTH_TEST)
            glUseProgram(program)

        lightTarget = np.array([0.0,0.0,0.0], np.float32)
        lightPos = -light_dir_world * 80.0
        lightView = lookAt(lightPos, lightTarget, np.array([0.0,1.0,0.0], np.float32))
        lightProj = ortho(-40,40,-40,40, 1.0, 200.0)
        lightSpace = lightProj @ lightView

        loc_lspace = glGetUniformLocation(program,"lightSpaceMatrix")
        if loc_lspace!=-1: glUniformMatrix4fv(loc_lspace,1,GL_FALSE,lightSpace.T)
        loc_ldir = glGetUniformLocation(program,"lightDir")
        if loc_ldir!=-1: glUniform3fv(loc_ldir,1,light_dir_world)
        loc_lcol = glGetUniformLocation(program,"lightColor")
        if loc_lcol!=-1: glUniform3fv(loc_lcol,1,light_color)
        loc_vpos = glGetUniformLocation(program,"viewPos")
        if loc_vpos!=-1: glUniform3fv(loc_vpos,1,cam.position())

        loc_useTex = glGetUniformLocation(program,"useTexture")
        loc_emis   = glGetUniformLocation(program,"isEmissive")
        loc_diff   = glGetUniformLocation(program,"diffuseMap")
        loc_shadow = glGetUniformLocation(program,"shadowMap")
        if loc_shadow!=-1:
            glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, shadow.depthTex)
            glUniform1i(loc_shadow,1)

        # Órbitas
        if draw_orbits:
            glUseProgram(color_prog)
            u_v = glGetUniformLocation(color_prog,"view")
            u_p = glGetUniformLocation(color_prog,"projection")
            u_m = glGetUniformLocation(color_prog,"model")
            u_c = glGetUniformLocation(color_prog,"color")
            glUniformMatrix4fv(u_p,1,GL_FALSE,proj.T)
            glUniformMatrix4fv(u_v,1,GL_FALSE,view.T)
            for p, loop in orbits.items():
                M = np.eye(4, dtype=np.float32)
                glUniformMatrix4fv(u_m,1,GL_FALSE,M.T)
                glUniform3f(u_c, 0.35,0.45,0.9)
                loop.draw()
            epos = earth.world_position()
            M = np.eye(4, dtype=np.float32); M[0,3],M[1,3],M[2,3] = epos[0],epos[1],epos[2]
            glUniformMatrix4fv(u_m,1,GL_FALSE,M.T)
            glUniform3f(u_c, 0.7,0.7,0.7)
            moon_orbit.draw()
            glUseProgram(program)

        # Planetas
        for p in planets:
            loc_model = glGetUniformLocation(program,"model")
            M = p.model_matrix()
            glUniformMatrix4fv(loc_model,1,GL_FALSE,M.T)
            if loc_useTex!=-1: glUniform1i(loc_useTex, 1 if with_textures else 0)
            if loc_emis!=-1:   glUniform1i(loc_emis, 1 if p.emissive else 0)
            if with_textures and loc_diff!=-1:
                glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, p.texture); glUniform1i(loc_diff,0)
            sphere.draw()

        # Anillo
        if draw_rings:
            glUseProgram(ring_prog)
            u_v = glGetUniformLocation(ring_prog,"view")
            u_p = glGetUniformLocation(ring_prog,"projection")
            u_m = glGetUniformLocation(ring_prog,"model")
            u_d = glGetUniformLocation(ring_prog,"diffuseMap")
            glUniformMatrix4fv(u_p,1,GL_FALSE,proj.T)
            glUniformMatrix4fv(u_v,1,GL_FALSE,view.T)
            M = np.eye(4, dtype=np.float32)
            spos = sat.world_position()
            M[0,3],M[1,3],M[2,3] = spos[0], spos[1], spos[2]
            glUniformMatrix4fv(u_m,1,GL_FALSE,M.T)
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, tex_ring); glUniform1i(u_d,0)
            glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glDisable(GL_CULL_FACE)
            ring.draw()
            glEnable(GL_CULL_FACE)
            glDisable(GL_BLEND)

        glUseProgram(0)
        return view, lightSpace

    # Main loop
    clock = pg.time.Clock()
    running=True; paused=False; time_scale=1.0; selected=None
    while running:
        dt = clock.tick(60)/1000.0
        for e in pg.event.get():
            if e.type == pg.QUIT: running=False
            elif e.type == pg.KEYDOWN:
                if e.key == pg.K_ESCAPE: running=False
                elif e.key == pg.K_p: paused = not paused
                elif e.key == pg.K_r: cam = OrbitCamera()  # reset
                elif e.key == pg.K_f: time_scale = 10.0 if time_scale==1.0 else 1.0
                elif e.key == pg.K_0: cam.set_follow_target(sun, dist=8.0)
                elif e.key in (pg.K_1,pg.K_2,pg.K_3,pg.K_4,pg.K_5,pg.K_6,pg.K_7,pg.K_8,pg.K_9,pg.K_m):
                    mapping = {
                        pg.K_1: merc, pg.K_2: venus, pg.K_3: earth, pg.K_m: moon, pg.K_4: mars,
                        pg.K_5: jup,  pg.K_6: sat,   pg.K_7: ura,   pg.K_8: nep,  pg.K_9: nep
                    }
                    target = mapping.get(e.key, None)
                    if target is not None:
                        cam.set_follow_target(target)  # seguir planeta
            elif e.type == pg.MOUSEBUTTONDOWN and e.button == 1:
                # marcar click para hacer picking
                selected = ('_CLICK_', np.array(pg.mouse.get_pos(), dtype=np.float32))
            cam.handle_event(e)

        if not paused:
            for p in planets: p.update(dt*time_scale)
            cam.update()

        glViewport(0,0,W,H)

        # pass 1: sombra (sin estrellas)
        glBindFramebuffer(GL_FRAMEBUFFER, shadow.fbo)
        glViewport(0,0,shadow.size, shadow.size)
        glClear(GL_DEPTH_BUFFER_BIT)
        glCullFace(GL_FRONT)
        render_scene(depth_prog, with_textures=False, draw_orbits=False, draw_rings=False, draw_stars=False)
        glCullFace(GL_BACK)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

        # pass 2: escena (con estrellas)
        glViewport(0,0,W,H)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        view, lightSpace = render_scene(planet_prog, with_textures=True, draw_orbits=True, draw_rings=True, draw_stars=True)

        # picking + zoom al clic
        if isinstance(selected, tuple) and selected[0]=='_CLICK_':
            mx,my = selected[1]
            ray_o = cam.position()
            ray_d = screen_ray(mx,my,W,H, perspective(math.radians(60.0), W/float(H), 0.1, 600.0), view)
            best_t=None; best=None
            for p in planets:
                t = ray_sphere_intersect(ray_o, ray_d, p.world_position(), p.radius*1.05)
                if t is not None and (best_t is None or t < best_t): best_t, best = t, p
            selected = best
            if selected is not None:
                cam.set_follow_target(selected)  # zoom y seguir

        # Panel de información
        if selected is not None:
            lines = [selected.name] + [f"{k}: {v}" for k,v in selected.info.items()]
            pad = 10
            rows_h = [title_font.get_height()] + [font.get_height() for _ in selected.info]
            w = max(title_font.size(lines[0])[0], *[font.size(s)[0] for s in lines[1:]]) + pad*2
            h = sum(rows_h) + pad*2 + 6*(len(rows_h)-1)
            panel = pg.Surface((w, h), pg.SRCALPHA)
            panel.fill((0,0,0,170))
            y = pad
            panel.blit(title_font.render(lines[0], True, (255,230,150)), (pad, y))
            y += rows_h[0] + 6
            for s in lines[1:]:
                panel.blit(font.render(s, True, (230,230,240)), (pad, y))
                y += font.get_height() + 6
            screen.blit(panel, (10, 10))

        fps = font.render(f"{clock.get_fps():.0f} FPS  |  Click: zoom/seguir  0-9/M: saltar  P: pausa  F: x10  R: reset", True, (200,200,200))
        screen.blit(fps, (10, H-28))
        pg.display.flip()

    pg.quit()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        pg.quit()
        raise


