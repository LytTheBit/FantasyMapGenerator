"""Small Tkinter interface: sliders, fast preview and full renders."""
import json
import queue
import random
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

from mapgen.config import load_config
from mapgen.detail import generate_detail
from mapgen.world import generate_world

SLIDERS = [("seed", 0, 999, 1), ("plates", 4, 30, 1), ("tectonic_strength", 0, 2, 0.05),
           ("hills", 0, 1, 0.05), ("minor_ranges", 0, 150, 5), ("erosion", 0, 2, 0.1), ("equator_temp", 10, 45, 1),
           ("pole_temp", -50, 10, 1), ("rainfall", 0.3, 2, 0.05),
           ("moisture_reach", 0.05, 0.6, 0.01), ("season_shift", 0, 20, 1),
           ("river_threshold", 0.00005, 0.002, 0.00005), ("coast_roughness", 0, 2, 0.1)]
LAYERS = ["combined", "plates", "winds_july", "winds_january", "changes", "biomes", "geography", "elevation", "temperature",
          "temperature_july", "temperature_january", "moisture",
          "moisture_july", "moisture_january"]
PREVIEW = 800


class App:
    def __init__(self, root):
        self.root, self.busy, self.messages = root, False, queue.Queue()
        self.cfg = load_config(Path(__file__).with_name("config.json"))
        self.preview_dir = Path(tempfile.mkdtemp())
        root.title("Fantasy Map Generator")
        side = ttk.Frame(root, padding=8)
        side.pack(side="left", fill="y")
        self.vars = {}
        for name, lo, hi, step in SLIDERS:
            var = self.vars[name] = tk.DoubleVar(value=self.cfg.get(name, 40))
            tk.Scale(side, label=name, variable=var, from_=lo, to=hi,
                     resolution=step, orient="horizontal", length=230).pack()
        for text, command in (("Load mask...", self.pick_mask), ("Load painting...", self.pick_paint),
                              ("Remove painting", self.drop_paint),
                              ("Random seed", self.random_seed), ("Preview", self.preview),
                              ("Render world", self.full),
                              ("Render detailed planet", self.detail),
                              ("Save settings", self.save)):
            ttk.Button(side, text=text, command=command).pack(fill="x", pady=1)
        self.layer = tk.StringVar(value="combined")
        box = ttk.Combobox(root, textvariable=self.layer, values=LAYERS, state="readonly")
        box.pack(pady=4)
        box.bind("<<ComboboxSelected>>", lambda _: self.show())
        self.canvas = ttk.Label(root)
        self.canvas.pack(padx=8, pady=4)
        self.status = ttk.Label(root, text="Ready")
        self.status.pack()
        self.poll()

    def current(self):
        cfg = dict(self.cfg)
        for name, var in self.vars.items():
            value = var.get()
            cfg[name] = int(value) if name in ("seed", "plates", "minor_ranges") else value
        return cfg

    def run(self, task):
        if self.busy:
            return
        self.busy = True
        cfg, log = self.current(), self.messages.put

        def work():
            try:
                task(cfg, log)
                log("Ready")
            except Exception as error:  # shown in the status bar
                log(f"Error: {error}")
            self.busy = False

        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        while not self.messages.empty():
            text = self.messages.get()
            self.status.config(text=text)
            if text == "Ready":
                self.show()
        self.root.after(150, self.poll)

    def show(self):
        path = self.preview_dir / f"{self.layer.get()}.png"
        if path.exists():
            img = Image.open(path)
            img.thumbnail((PREVIEW, PREVIEW))
            self.photo = ImageTk.PhotoImage(img)
            self.canvas.config(image=self.photo)

    def preview(self):
        self.run(lambda cfg, log: generate_world(cfg, PREVIEW, self.preview_dir, log))

    def full(self):
        self.run(lambda cfg, log: generate_world(cfg, log=log))

    def detail(self):
        self.run(lambda cfg, log: generate_detail(generate_world(cfg, log=log), cfg, log=log))

    def pick_mask(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.bmp")])
        if path:
            self.cfg["land_mask"] = path
            self.preview()

    def pick_paint(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png")])
        if path:
            self.cfg["paint_mask"] = path
            self.preview()

    def drop_paint(self):
        self.cfg["paint_mask"] = None
        self.preview()

    def random_seed(self):
        self.vars["seed"].set(random.randrange(1000))
        self.preview()

    def save(self):
        file = Path(__file__).with_name("config.json")
        data = json.loads(file.read_text(encoding="utf-8"))
        data.update({k: v for k, v in self.current().items() if k in self.vars})
        mask = Path(self.cfg["land_mask"])
        data["land_mask"] = str(mask.relative_to(file.parent.resolve())
                                if mask.is_relative_to(file.parent.resolve()) else mask)
        data["paint_mask"] = self.cfg.get("paint_mask")
        file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.messages.put("Settings saved")


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()
