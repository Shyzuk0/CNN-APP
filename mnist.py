from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.datasets import mnist
from drawapp import DrawApp

MODEL = Path(__file__).with_name('mnist_model_v2.keras')

def main():
    if MODEL.exists():
        model = models.load_model(MODEL)
    else:
        (x,y),(xt,yt) = mnist.load_data()
        x = x[...,None].astype('float32') / 255
        xt = xt[...,None].astype('float32') / 255
        model = models.Sequential([
            layers.Input((28,28,1)),
            layers.RandomRotation(0.06, fill_mode='constant'),
            layers.RandomTranslation(0.10,0.10, fill_mode='constant'),
            layers.RandomZoom(0.15, fill_mode='constant'),
            layers.Conv2D(32,3,padding='same',use_bias=False),
            layers.BatchNormalization(), layers.Activation('relu'),
            layers.Conv2D(32,3,padding='same',activation='relu'),
            layers.MaxPooling2D(), layers.Dropout(0.15),
            layers.Conv2D(64,3,padding='same',use_bias=False),
            layers.BatchNormalization(), layers.Activation('relu'),
            layers.Conv2D(64,3,padding='same',activation='relu'),
            layers.MaxPooling2D(), layers.Dropout(0.25),
            layers.Flatten(), layers.Dense(128,activation='relu'),
            layers.Dropout(0.35), layers.Dense(10,activation='softmax')
        ])
        model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
        model.summary()
        model.fit(x,y,batch_size=128,epochs=20,validation_split=0.1,callbacks=[
            callbacks.ModelCheckpoint(str(MODEL),monitor='val_accuracy',mode='max',save_best_only=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss',factor=0.5,patience=2),
            callbacks.EarlyStopping(monitor='val_loss',patience=5)
        ])
        model = models.load_model(MODEL)
        loss,acc = model.evaluate(xt,yt)
        print(f'Testovací přesnost: {acc*100:.2f} %; ztráta: {loss:.4f}')
    DrawApp(model)

if __name__ == '__main__':
    main()
