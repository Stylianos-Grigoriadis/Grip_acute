"""Run this file in PyCharm to watch recorded practice trials."""
import tkinter as tk
from tkinter import ttk, messagebox
from time import perf_counter
from itertools import count
from PIL import Image, ImageTk
from signals import HERE, GROUPS, locate, mvc_table, read
from renderer import Scene, SIZE

DEFAULTS = {'Blocked': 'Sine_10', 'Structured': 'Pink_10', 'Random': 'White_10'}
SET = 1
SCREEN = 60
WINDOW = 4.5


class Player:
    def __init__(self, root):
        self.root = root
        root.title('Handgrip  |  Practice replay')
        root.minsize(760, 420)
        self.data = locate()
        self.table = mvc_table(self.data)
        self.scene = None
        self.playing = False
        self.loop = tk.BooleanVar(value=True)
        self.position = tk.DoubleVar()
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill='x')

        def selector(label, values, width, callback):
            ttk.Label(bar, text=label).pack(side='left', padx=(6, 3))
            box = ttk.Combobox(bar, values=values, state='readonly', width=width)
            box.pack(side='left', padx=(0, 6))
            box.bind('<<ComboboxSelected>>', callback)
            return box

        self.group = selector('Condition', list(GROUPS.values()), 12, self.change_group)
        self.person = selector('Participant', (), 11, self.load)
        self.number = selector('Set', list(range(1, 11)), 3, self.load)
        self.speed = selector('Speed', ['0.25', '0.5', '1', '1.5', '2'], 5, self.rebase)
        self.speed.set('1')
        self.number.set(SET)
        self.group.current(0)
        ttk.Checkbutton(bar, text='Loop', variable=self.loop).pack(side='left')
        self.status = ttk.Label(root, padding=(12, 4))
        self.status.pack(side='bottom', fill='x')
        row = ttk.Frame(root, padding=8)
        row.pack(side='bottom', fill='x')
        self.play = ttk.Button(row, text='Play', command=self.toggle)
        self.play.pack(side='left')
        ttk.Button(row, text='Restart', command=self.restart).pack(side='left', padx=4)
        self.slider = ttk.Scale(row, variable=self.position, command=self.seek)
        self.slider.pack(side='left', fill='x', expand=True, padx=6)
        self.clock = ttk.Label(row, width=20, anchor='center')
        self.clock.pack(side='left')
        self.entry = ttk.Entry(row, width=8)
        self.entry.pack(side='left')
        self.entry.bind('<Return>', self.jump)
        ttk.Button(row, text='Go (s)', width=7, command=self.jump).pack(side='left')
        ttk.Button(row, text='Save frame', command=self.save).pack(side='left', padx=5)
        self.canvas = tk.Canvas(root, width=960, height=540, bg='#17212b', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.item = self.canvas.create_image(0, 0)
        self.canvas.bind('<Configure>', self.resize)
        self.change_group()
        self.timer = root.after(30, self.tick)
        root.protocol('WM_DELETE_WINDOW', self.close)

    def change_group(self, event=None):
        prefix = list(GROUPS)[self.group.current()] + '_'
        ids = sorted((i for i in self.table.index if i.startswith(prefix)),
                     key=lambda i: int(i.split('_')[-1]))
        self.person.configure(values=ids)
        default = DEFAULTS[self.group.get()]
        self.person.set(default if default in ids else ids[0])
        self.load()

    def load(self, event=None):
        self.pause()
        self.scene = None
        self.entry.delete(0, 'end')
        try:
            trial = read(self.data, self.table, self.person.get(), int(self.number.get()))
            self.scene = Scene(trial, SCREEN, WINDOW)
        except Exception as error:
            self.canvas.itemconfigure(self.item, image='')
            self.clock.configure(text='Unavailable')
            self.status.configure(text=str(error))
            return
        self.start, self.end = map(float, self.scene.t[[0, -1]])
        self.slider.configure(from_=self.start, to=self.end)
        a, b = self.scene.u[[0, -1]]
        self.status.configure(text=f'Raw force    |    Target events {a:.4f} to {b:.4f} s    |    Screen {SCREEN}% MVC    |    Window {WINDOW} s')
        self.restart()

    def resize(self, event):
        if self.scene:
            self.draw(self.time)

    def draw(self, time):
        self.time = min(self.end, max(self.start, round(time, 6)))
        self.position.set(self.time)
        self.clock.configure(text=f'{self.time:.4f} / {self.end:.4f} s')
        self.frame = self.scene.frame(self.time)
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        ratio = min(w / SIZE[0], h / SIZE[1])
        size = tuple(max(1, round(n * ratio)) for n in SIZE)
        im = self.frame if size == SIZE else self.frame.resize(size, Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(im)
        self.canvas.coords(self.item, w / 2, h / 2)
        self.canvas.itemconfigure(self.item, image=self.photo)

    def pause(self):
        self.playing = False
        self.play.configure(text='Play')

    def rebase(self, event=None):
        if self.scene:
            self.origin = self.time
            self.anchor = perf_counter()

    def toggle(self):
        if not self.scene:
            return
        if self.playing:
            self.pause()
        else:
            if self.time >= self.end:
                self.draw(self.start)
            self.rebase()
            self.playing = True
            self.play.configure(text='Pause')

    def restart(self):
        if self.scene:
            self.pause()
            self.draw(self.start)
            self.toggle()

    def seek(self, value):
        if self.scene:
            self.pause()
            self.draw(float(value))

    def jump(self, event=None):
        if self.scene:
            try:
                value = float(self.entry.get())
                if not self.start <= value <= self.end:
                    raise ValueError
                self.seek(value)
            except ValueError:
                self.status.configure(text=f'Enter seconds from {self.start} to {self.end}')

    def tick(self):
        if self.playing:
            now = self.origin + (perf_counter() - self.anchor) * float(self.speed.get())
            if now >= self.end:
                if self.loop.get():
                    now = self.start + (now - self.start) % (self.end - self.start)
                    self.draw(now)
                    self.rebase()
                else:
                    self.pause()
                    self.draw(self.end)
            else:
                self.draw(now)
        self.timer = self.root.after(25, self.tick)

    def save(self):
        if not self.scene:
            return
        self.pause()
        folder = HERE / 'output' / 'frames'
        stem = f'{self.person.get()}_set{self.number.get()}_{self.time:.6f}s'
        try:
            folder.mkdir(parents=True, exist_ok=True)
            for i in count():
                path = folder / (stem + (f'_{i}' if i else '') + '.png')
                try:
                    with path.open('xb') as f:
                        self.frame.save(f, format='PNG')
                    self.status.configure(text=f'Saved   output / frames / {path.name}')
                    return path
                except FileExistsError:
                    continue
        except OSError as error:
            self.status.configure(text=str(error))

    def close(self):
        self.root.after_cancel(self.timer)
        self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    try:
        player = Player(root)
    except Exception as error:
        messagebox.showerror('Cannot load practice data', str(error), parent=root)
        root.destroy()
        raise
    root.mainloop()
