import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw, ImageOps, ImageTk
import numpy as np


def preprocess(image):
    ink = ImageOps.invert(image)
    box = ink.getbbox()
    if box is None:
        return None
    ink = ink.crop(box)
    w,h = ink.size
    scale = 20 / max(w,h)
    ink = ink.resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.LANCZOS)
    out = Image.new('L',(28,28))
    out.paste(ink,((28-ink.width)//2,(28-ink.height)//2))
    a = np.asarray(out,dtype=np.float32)
    yy,xx = np.indices(a.shape)
    dx = int(round(13.5-(xx*a).sum()/a.sum()))
    dy = int(round(13.5-(yy*a).sum()/a.sum()))
    return out.transform((28,28),Image.Transform.AFFINE,(1,0,-dx,0,1,-dy))

class DrawApp:
    def __init__(self,model):
        self.model=model
        self.root=tk.Tk()
        self.root.title('MNIST CNN V2')
        self.canvas=tk.Canvas(self.root,width=280,height=280,bg='white',highlightthickness=0)
        self.canvas.pack(padx=10,pady=10)
        self.image=Image.new('L',(280,280),'white')
        self.draw=ImageDraw.Draw(self.image)
        self.last=None
        self.canvas.bind('<Button-1>',self.start)
        self.canvas.bind('<B1-Motion>',self.paint)
        self.canvas.bind('<ButtonRelease-1>',lambda e: setattr(self,'last',None))
        tk.Button(self.root,text='Předpovědět',command=self.predict).pack(fill='x')
        tk.Button(self.root,text='Smazat',command=self.clear).pack(fill='x')
        self.result=tk.Label(self.root,text='Nakresli číslici',font=('Sans',18))
        self.result.pack()
        self.preview=tk.Label(self.root)
        self.preview.pack()
        self.bars=tk.Label(self.root,justify='left',font=('Monospace',10))
        self.bars.pack(padx=10,pady=5)
        self.root.mainloop()
    def start(self,e):
        self.last=None
        self.paint(e)
    def paint(self,e):
        x,y=e.x,e.y
        r=10
        if self.last is not None:
            self.canvas.create_line(*self.last,x,y,width=2*r,fill='black',capstyle=tk.ROUND)
            self.draw.line([self.last,(x,y)],fill='black',width=2*r)
        self.canvas.create_oval(x-r,y-r,x+r,y+r,fill='black',outline='black')
        self.draw.ellipse((x-r,y-r,x+r,y+r),fill='black')
        self.last=(x,y)
    def clear(self):
        self.canvas.delete('all')
        self.draw.rectangle((0,0,279,279),fill='white')
        self.last=None
        self.result.config(text='Nakresli číslici')
        self.preview.config(image='')
        self.bars.config(text='')
    def predict(self):
        small=preprocess(self.image)
        if small is None:
            messagebox.showinfo('Prázdné plátno','Nejdříve nakresli číslici.')
            return
        self.photo=ImageTk.PhotoImage(small.resize((112,112),Image.Resampling.NEAREST))
        self.preview.config(image=self.photo)
        a=np.asarray(small,dtype=np.float32).reshape(1,28,28,1)/255
        p=self.model.predict(a,verbose=0)[0]
        n=int(np.argmax(p))
        self.result.config(text=f'Číslice: {n} ({p[n]*100:.1f} %)')
        self.bars.config(text='\n'.join(f'{i}: {p[i]*100:5.1f}%  '+ '█'*round(float(p[i])*20) for i in range(10)))
        print(f'Předpověď: {n}, skóre: {p[n]*100:.2f} %')
