import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw, ImageOps
import numpy as np

class DrawApp:
    def __init__(self, model):
        self.model = model
        self.root = tk.Tk()
        self.root.title('Nakresli číslici')
        self.canvas = tk.Canvas(self.root, width=280, height=280, bg='white')
        self.canvas.pack()
        tk.Button(self.root, text='Předpovědět', command=self.predict).pack()
        tk.Button(self.root, text='Smazat', command=self.clear).pack()
        self.canvas.bind('<B1-Motion>', self.paint)
        self.canvas.bind('<Button-1>', self.paint)
        self.image = Image.new('L', (280, 280), 'white')
        self.draw = ImageDraw.Draw(self.image)
        self.root.mainloop()

    def paint(self, event):
        box = (event.x-8, event.y-8, event.x+8, event.y+8)
        self.canvas.create_oval(*box, fill='black', outline='black')
        self.draw.ellipse(box, fill='black')

    def clear(self):
        self.canvas.delete('all')
        self.draw.rectangle([0, 0, 280, 280], fill='white')

    def predict(self):
        small = ImageOps.invert(self.image.resize((28, 28)))
        small = (np.array(small).astype('float32') / 255).reshape(1, 28, 28, 1)
        prediction = self.model.predict(small, verbose=0)
        number = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        result = f'Předpovězená číslice: {number}\nJistota modelu: {confidence:.2f} %'
        print(result)
        messagebox.showinfo('Výsledek', result)
