from pathlib import Path
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from drawapp import DrawApp

MODEL_PATH = Path(__file__).with_name('mnist_model.keras')

def main():
    if MODEL_PATH.exists():
        print('Načítám uložený model...')
        model = models.load_model(MODEL_PATH)
    else:
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255
        X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255
        y_train = to_categorical(y_train, 10)
        y_test = to_categorical(y_test, 10)
        model = models.Sequential([
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dense(10, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        model.summary()
        model.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.1)
        test_loss, test_acc = model.evaluate(X_test, y_test)
        print(f'Testovací přesnost: {test_acc * 100:.2f} %')
        print(f'Testovací ztráta: {test_loss:.4f}')
        model.save(MODEL_PATH)
    DrawApp(model)

if __name__ == '__main__':
    main()
