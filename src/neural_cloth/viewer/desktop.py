"""Desktop inspector for the XPBD cloth solver."""

from dataclasses import replace
from math import cos, sin, floor, log10
from time import perf_counter
import tkinter as tk

import numpy as np

from neural_cloth.physics.collisions import contact_masks, demo_sphere
from neural_cloth.physics.solver import XPBDSolver, max_strain, rms_turn_degrees
from neural_cloth.physics.mesh import initialize_cloth


BG, PANEL, TEXT, MUTED = "#101822", "#192634", "#eff6fa", "#acc0d2"
MINT, GOLD = "#6ae5c1", "#ffc26a"


def camera_basis(yaw, pitch):
    return np.array([[cos(yaw), 0, -sin(yaw)],
                      [sin(yaw)*sin(pitch), -cos(pitch), cos(yaw)*sin(pitch)],
                      [sin(yaw)*cos(pitch), sin(pitch), cos(yaw)*cos(pitch)]])


def project(points, width, height, yaw, pitch, zoom, pan, bounds=None):
    """Fit a separate reference volume so moving points cannot shift a fixed view."""
    basis = camera_basis(yaw, pitch)
    view = points @ basis.T
    frame = view[:, :2] if bounds is None else bounds @ basis[:2].T
    xy = view[:, :2]
    scale = zoom * min(np.maximum([width-100, height-110], 1) /
                       np.maximum(np.ptp(frame, axis=0), 1e-9))
    xy -= (frame.min(axis=0) + frame.max(axis=0)) / 2
    xy *= scale
    xy += np.array([width/2, height/2]) + pan
    return xy, view[:, 2], scale


def ground_grid(config):
    radius = .75 * config.side_length
    y = config.floor_y
    lines = []
    for t in np.linspace(-radius, radius, 13):
        lines.extend([((-radius, y, t), (radius, y, t)),
                      ((t, y, -radius), (t, y, radius))])
    return np.array(lines).reshape(-1, 3)


class Playback:
    def __init__(self, config):
        self.config = config
        self.stretch = self.shear = self.bend = True
        self.floor, self.sphere = True, None
        self.reset()

    def reset(self):
        self.mesh, self.state = initialize_cloth(self.config)
        self.solver = XPBDSolver(self.mesh)
        self.peaks = np.zeros(4)
        self.frame = 0
        self.running = False

    def advance(self):
        if self.frame < self.config.frames:
            for _ in range(self.config.substeps):
                self.solver.substep(self.state, self.config, stretch=self.stretch,
                                    shear=self.shear, bend=self.bend,
                                    floor=self.floor, sphere=self.sphere)
            p = self.state.positions
            self.peaks = np.maximum(self.peaks, [
                max_strain(p, self.mesh.stretch), max_strain(p, self.mesh.shear),
                max_strain(p, self.mesh.bend), rms_turn_degrees(p, self.mesh.bend)
            ])
            self.frame += 1
        if self.frame >= self.config.frames:
            self.running = False


class Viewer:
    def __init__(self, root, config):
        self.root = root
        self.sim = Playback(config)
        root.title("Neural Cloth Physics  |  Motion inspector")
        root.geometry("1080x720")
        root.minsize(990, 660)
        root.configure(bg=BG)
        root.option_add("*Font", "{Segoe UI} 10")
        side = tk.Frame(root, bg=PANEL, padx=18, pady=12)
        side.pack(side="right", fill="y")
        bar = tk.Frame(root, bg=BG, padx=18, pady=12)
        bar.pack(side="bottom", fill="x")
        self.grid = ground_grid(config)
        self.home = np.vstack((self.sim.mesh.rest_positions, self.grid))
        self.bounds = self.home
        self.auto = tk.BooleanVar(value=False)
        self.ground = tk.BooleanVar(value=True)
        self.ghost = tk.BooleanVar(value=False)
        tools = tk.Frame(root, bg=BG, padx=12, pady=4)
        tools.pack(side="top", fill="x")
        for title, var, command in [("Auto-fit", self.auto, self.change_camera),
                                    ("Ground grid", self.ground, self.draw),
                                    ("Ghost mesh", self.ghost, self.draw)]:
            tk.Checkbutton(tools, text=title, variable=var, command=command,
                           bg=BG, fg=TEXT, selectcolor=PANEL, activebackground=BG,
                           activeforeground=TEXT, highlightthickness=0).pack(side="left", padx=5)
        self.mode = tk.Label(tools, bg=BG, fg=MINT)
        self.mode.pack(side="right")
        controls = tk.Frame(root, bg=PANEL, padx=8, pady=4)
        controls.pack(side="top", fill="x")
        self.enabled = {}
        self.compliance = {}
        for group in ("stretch", "shear", "bend"):
            active = tk.BooleanVar(value=True)
            self.enabled[group] = active
            tk.Checkbutton(controls, text=group.title(), variable=active, bg=PANEL,
                           fg=MINT, selectcolor=BG, activebackground=PANEL,
                           activeforeground=TEXT, command=self.reset).pack(side="left")
            value = tk.StringVar(value=f"{getattr(config, group + '_compliance'):.0e}")
            self.compliance[group] = value
            menu = tk.OptionMenu(controls, value, "0", "1e-06", "1e-05", "1e-04",
                                 "1e-03", "1e-02", command=lambda _: self.reset())
            menu.config(width=6, bg=BG, fg=TEXT, highlightthickness=0, relief="flat")
            menu.pack(side="left", padx=(0, 8))
        tk.Label(controls, text="Sweeps", bg=PANEL, fg=TEXT).pack(side="left")
        self.sweeps = tk.IntVar(value=config.iterations)
        menu = tk.OptionMenu(controls, self.sweeps, 1, 2, 4, 8, 12, 16, 24,
                             command=lambda _: self.reset())
        menu.config(width=3, bg=BG, fg=TEXT, highlightthickness=0, relief="flat")
        menu.pack(side="left")
        tk.Label(controls, text="m/N",
                 bg=PANEL, fg=MUTED).pack(side="right")
        contacts = tk.Frame(root, bg=BG, padx=8)
        contacts.pack(side="top", fill="x")
        self.floor = tk.BooleanVar(value=True)
        self.ball = tk.BooleanVar(value=False)
        self.radius = tk.StringVar(value="0.22")
        for name, var in (("Floor", self.floor), ("Sphere", self.ball)):
            tk.Checkbutton(contacts, text=name, variable=var, command=self.change_contacts,
                           bg=BG, fg=TEXT, selectcolor=PANEL, activebackground=BG,
                           activeforeground=TEXT, highlightthickness=0).pack(side="left")
        tk.Label(contacts, text="Radius (m)", fg=MUTED, bg=BG).pack(side="left")
        menu = tk.OptionMenu(contacts, self.radius, "0.15", "0.22", "0.30",
                             command=lambda _: self.change_contacts())
        menu.config(bg=PANEL, fg=TEXT, relief="flat", highlightthickness=0)
        menu.pack(side="left")
        self.counts = []
        for color in ("#67caff", "#ff91ba"):
            item = tk.Label(contacts, fg=color, bg=BG, padx=6)
            item.pack(side="left")
            self.counts.append(item)
        self.strain = tk.Label(root, bg=BG, fg=GOLD, pady=3)
        self.strain.pack(side="top")
        self.canvas = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.yaw, self.pitch, self.zoom, self.pan = -.42, .58, 1., np.zeros(2)
        self.fps = 0.
        self.clock = perf_counter()

        def label(text, color=MUTED, size=10):
            item = tk.Label(side, text=text, fg=color, bg=PANEL,
                            font=("Segoe UI", size, "bold"), justify="left")
            item.pack(anchor="w", pady=(6, 2))
            return item

        def button(parent, text, command, primary=False):
            item = tk.Button(parent, text=text, command=command, relief="flat",
                             bg=MINT if primary else "#2c4054", fg=BG if primary else TEXT,
                             activebackground=GOLD, padx=12, pady=5, cursor="hand2")
            item.pack(side="left", padx=(0, 7))
            return item

        label("PHASE  1.6     /     XPBD", MINT)
        label("Motion inspector", TEXT, 16)
        label("Forces", TEXT, 12)
        self.sliders = {}
        for name, title, low, high, step in [
                ("gravity_y", "Gravity Y  (m/s²)", -20, 10, .01),
                ("damping", "Damping  (1/s)", 0, 5, .01),
                ("substeps", "Substeps per frame", 1, 16, 1)]:
            slider = tk.Scale(side, label=title, from_=low, to=high, resolution=step,
                              orient="horizontal", length=234, bg=PANEL, fg=TEXT,
                              troughcolor=BG, activebackground=MINT, highlightthickness=0,
                              sliderrelief="flat", sliderlength=14, width=10)
            slider.set(getattr(config, name))
            slider.pack(fill="x")
            self.sliders[name] = slider

        label("Display only", TEXT, 12)
        self.layers = {}
        for key, title, color in [
                ("particles", "Particles", TEXT), ("stretch", "Wireframe / stretch", MINT),
                ("shear", "Shear diagonals", "#cda7ff"), ("bend", "Bend links", "#ff9c86"),
                ("surface", "Shaded surface", "#81bfff"), ("velocity", "Velocity (0.1 s)", GOLD)]:
            var = tk.BooleanVar(value=key in ("particles", "stretch"))
            self.layers[key] = var
            tk.Checkbutton(side, text=title, variable=var, command=self.draw,
                           bg=PANEL, fg=color, activebackground=PANEL, activeforeground=TEXT,
                           selectcolor=BG, highlightthickness=0).pack(anchor="w")
        label("Gold dots = stationary pins", GOLD)
        label("Blue = floor contact\nPink = sphere contact", MUTED)
        self.stats = label("", TEXT)
        self.play = button(bar, "Play", self.toggle, True)
        button(bar, "Step", self.step)
        button(bar, "Reset", self.reset)
        button(bar, "Fit view", self.fit)
        self.slow = tk.BooleanVar(value=True)
        tk.Checkbutton(bar, text="0.25x", variable=self.slow, bg=BG, fg=TEXT,
                       selectcolor=PANEL, activebackground=BG, activeforeground=TEXT,
                       highlightthickness=0).pack(side="left")
        self.time = tk.Label(bar, bg=BG, fg=TEXT)
        self.time.pack(side="right")
        c = self.canvas
        c.bind("<Configure>", self.draw)
        for number in (1, 3):
            c.bind(f"<ButtonPress-{number}>", self.start_drag)
        c.bind("<B1-Motion>", self.orbit)
        c.bind("<B3-Motion>", self.move)
        c.bind("<MouseWheel>", self.wheel)
        root.bind("<Return>", lambda e: self.step())
        root.bind("r", lambda e: self.reset())
        self.draw()
        self.tick()

    def start_drag(self, e):
        self.origin = np.array([e.x, e.y])

    def orbit(self, e):
        dx, dy = [e.x, e.y] - self.origin
        self.start_drag(e)
        self.yaw += dx * .008
        self.pitch = np.clip(self.pitch + dy * .008, -1.55, 1.55)
        self.draw()

    def move(self, e):
        self.pan += [e.x, e.y] - self.origin
        self.start_drag(e)
        self.draw()

    def wheel(self, e):
        self.zoom = np.clip(self.zoom * 1.12**np.sign(e.delta), .15, 10)
        self.draw()

    def change_contacts(self):
        self.sim.floor = self.floor.get()
        self.sim.sphere = (demo_sphere(self.sim.config.floor_y, float(self.radius.get()))
                           if self.ball.get() else None)
        self.reset()

    def change_camera(self):
        # Freeze the current framing when the user turns tracking off.
        if not self.auto.get():
            self.bounds = np.vstack((self.home, self.sim.state.positions))
        self.draw()

    def fit(self):
        self.bounds = np.vstack((self.home, self.sim.state.positions))
        self.yaw, self.pitch, self.zoom, self.pan = -.42, .58, 1., np.zeros(2)
        self.draw()

    def toggle(self):
        if self.sim.frame == self.sim.config.frames:
            self.reset()
        self.sim.running = not self.sim.running
        self.clock = None
        self.draw()

    def reset(self):
        self.sim.reset()
        self.bounds = self.home
        self.draw()

    def step(self):
        self.sim.running = False
        self.advance()
        self.draw()

    def advance(self):
        self.sim.stretch = self.enabled["stretch"].get()
        self.sim.shear = self.enabled["shear"].get()
        self.sim.bend = self.enabled["bend"].get()
        self.sim.config = replace(
            self.sim.config, iterations=self.sweeps.get(),
            stretch_compliance=float(self.compliance["stretch"].get()),
            shear_compliance=float(self.compliance["shear"].get()),
            bend_compliance=float(self.compliance["bend"].get()),
            **{k: v.get() for k, v in self.sliders.items()})
        self.sim.advance()

    def tick(self):
        start = perf_counter()
        if self.sim.running:
            self.fps = 0 if self.clock is None else 1 / max(start - self.clock, 1e-6)
            self.clock = start
            self.advance()
            self.draw()
        delay = (4 if self.slow.get() and self.sim.running else 1) / self.sim.config.fps - (perf_counter() - start)
        self.root.after(max(1, round(1000 * delay)), self.tick)

    def draw(self, event=None):
        c, sim = self.canvas, self.sim
        w, h = c.winfo_width(), c.winfo_height()
        c.delete("all")
        p, mesh = sim.state.positions, sim.mesh
        bounds = np.vstack((self.home, p)) if self.auto.get() else self.bounds
        points = np.vstack((p, mesh.rest_positions, self.grid))
        screen, depth, scale = project(points, w, h, self.yaw, self.pitch,
                                       self.zoom, self.pan, bounds)
        xy, rest, grid = np.split(screen, [len(p), 2*len(p)])
        self.mode.config(text="AUTO-FIT" if self.auto.get() else "FIXED CAMERA")
        if self.ground.get():
            for k, line in enumerate(grid.reshape(-1, 2, 2)):
                color = "#4a647d" if k in (12, 13) else "#293e50"
                c.create_line(*line.ravel(), fill=color, tags="ground")
        if sim.sphere is not None:
            # Wireframe great circles keep contact markers visible from either side.
            ball = sim.sphere
            center, _, _ = project(np.array([ball.center]), w, h, self.yaw, self.pitch,
                                   self.zoom, self.pan, bounds)
            x, y = center[0]
            radius = ball.radius * scale
            c.create_oval(x-radius, y-radius, x+radius, y+radius, outline="#d879a2",
                          width=2, tags="sphere")
            theta = np.linspace(0, 2*np.pi, 65)
            circle = np.column_stack((np.cos(theta), np.sin(theta)))
            axes = camera_basis(self.yaw, self.pitch)[:2].T
            for pair in ([0, 1], [1, 2], [2, 0]):
                ring = center + radius * (circle @ axes[pair])
                c.create_line(*ring.ravel(), fill="#995879", tags="sphere")
        if self.ghost.get():
            n = sim.config.grid_size
            rows = rest.reshape(n, n, 2)
            for line in list(rows) + list(rows.transpose(1, 0, 2)):
                c.create_line(*line.ravel(), fill="#7c91aa", dash=(3, 5), tags="ghost")
        if self.layers["surface"].get():
            faces = mesh.triangles
            a, b, d = p[faces].transpose(1, 0, 2)
            normals = np.cross(b-a, d-a)
            light = abs(normals @ [.3, .85, .4]) / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
            for k in np.argsort(depth[faces].mean(axis=1)):
                color = "#2255%02x" % int(90 + 135*light[k])
                c.create_polygon(*xy[faces[k]].ravel(), fill=color, outline=color)
        for name, color in [("stretch", "#438e87"), ("shear", "#b992ef"), ("bend", "#ff9c86")]:
            if self.layers[name].get():
                for line in xy[getattr(mesh, name).pairs]:
                    c.create_line(*line.ravel(), fill=color)
        if self.layers["velocity"].get():
            arrows = .1 * scale * (sim.state.velocities @ camera_basis(self.yaw, self.pitch)[:2].T)
            for start, offset in zip(xy[::4], arrows[::4]):
                if offset @ offset > 1:
                    c.create_line(*start, *(start + offset), fill=GOLD, arrow="last")
        if self.layers["particles"].get():
            for x, y in xy:
                c.create_oval(x-2, y-2, x+2, y+2, fill=MINT, outline="")
        masks = contact_masks(sim.state, sim.config.floor_y if sim.floor else None, sim.sphere)
        for mask, label, name, color in zip(masks, self.counts, ("Floor", "Sphere"),
                                              ("#67caff", "#ff91ba")):
            label.config(text=f"{name} contacts {mask.sum()}")
            for x, y in xy[mask]:
                c.create_oval(x-4, y-4, x+4, y+4, fill=color, outline=BG, tags="contact")
        for x, y in xy[mesh.pins]:
            c.create_oval(x-6, y-6, x+6, y+6, fill=GOLD, outline=BG, tags="pin")
        # Screen-space compass follows camera rotation only.
        origin = np.array([w-65, h-68])
        for name, color, direction in zip("XYZ", ("#ff9086", MINT, "#83bfff"),
                                           camera_basis(self.yaw, self.pitch)[:2].T):
            c.create_line(*origin, *(origin + 32*direction), fill=color, width=2, arrow="last")
            c.create_text(*(origin + 44*direction), text=name, fill=color)
        free = xy[sim.state.inv_masses > 0]
        if not np.any((free >= 0).all(axis=1) & (free <= [w, h]).all(axis=1)):
            c.create_text(w/2, h-55, fill=GOLD, text="Free particles off screen. Use Fit view or Auto-fit.")
        c.create_text(18, 18, anchor="nw", fill=TEXT,
                      text=f"{len(p)} particles    /    {len(mesh.triangles)} faces    /    {len(mesh.pins)} pins")
        c.create_text(18, h-18, anchor="sw", fill=MUTED,
                      text="Drag to orbit     Right-drag to pan     Scroll to zoom")
        # A world-space ruler makes automatic zoom changes visible.
        unit = 10.0 ** floor(log10(100 / scale))
        size = max(m * unit for m in (1, 2, 5) if m * unit * scale <= 100.001)
        c.create_line(w-22-size*scale, 34, w-22, 34, fill=MUTED, width=2)
        c.create_text(w-22, 20, anchor="e", fill=MUTED, text=f"{size:g} m")
        self.play.config(text="Pause" if sim.running else "Replay" if sim.frame == sim.config.frames else "Play")
        self.strain.config(text=f"Peaks    Stretch {sim.peaks[0]:.2%}    Diagonals {sim.peaks[1]:.2%}    "
                                f"Chord {sim.peaks[2]:.2%}    RMS turn {sim.peaks[3]:.2f}°")
        self.time.config(text=f"Frame {sim.frame} / {sim.config.frames}     {sim.frame/sim.config.fps:.3f} s")
        fps = f"{self.fps:.0f} FPS" if sim.running else "Paused"
        i = len(p)//2
        self.stats.config(text=f"Center Y     {p[i,1]:.3f} m\nSpeed        {np.linalg.norm(sim.state.velocities[i]):.3f} m/s\n{fps}")
