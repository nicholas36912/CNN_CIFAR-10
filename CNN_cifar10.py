import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Load the CIFAR-10 dataset
(trainImages, trainLabels), (testImages, testLabels) = tf.keras.datasets.cifar10.load_data()

X_train = trainImages[:1000] / 255
Y_train = trainLabels[:1000]

num_classes = 10

# One-hot encoding function
def one_hot_encode(labels, num_classes):
    one_hot_labels = np.zeros((len(labels), num_classes))
    for i in range(len(labels)):
        one_hot_labels[i, labels[i]] = 1
    return one_hot_labels

Y_train = one_hot_encode(Y_train, num_classes)

# Define activation functions
class Activations:
    @staticmethod
    def relu(x):
        return np.maximum(0, x)
    
    @staticmethod
    def relu_backward(dvalues, inputs):
        dvalues[inputs <= 0] = 0
        return dvalues

    @staticmethod
    def softmax(x):
        exps = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exps / np.sum(exps, axis=1, keepdims=True)

    @staticmethod
    def softmax_backward(dvalues, y_true):
        n_samples = y_true.shape[0]
        dvalues[range(n_samples), np.argmax(y_true, axis=1)] -= 1
        dvalues /= n_samples
        return dvalues

# Convolutional layer
class convolve3d:
    def __init__(self, num_filters, filter_size, channels):
        self.num_filters = num_filters
        self.filter_size = filter_size
        self.channels = channels
        self.kernel = np.random.randn(num_filters, filter_size, filter_size, channels) * np.sqrt(2. / (filter_size * filter_size * channels))


    def image_region(self, image):
        height, width, channels = image.shape
        self.image = image
        output_height = height - self.filter_size + 1
        output_width = width - self.filter_size + 1
        
        for i in range(output_height):
            for j in range(output_width):
                image_patch = image[i:i+self.filter_size, j:j+self.filter_size]
                yield image_patch, i, j

    def forward(self, image):
        height, width, channels = image.shape
        self.image = image
        self.output = np.zeros((height - self.filter_size + 1, width - self.filter_size + 1, self.num_filters))

        for image_patch, i, j in self.image_region(image):
            for f in range(self.num_filters):
                self.output[i, j, f] = np.sum(image_patch * self.kernel[f])
        self.output = Activations.relu(self.output)
        return self.output

    def backward(self, dvalues):
        dkernel = np.zeros_like(self.kernel)
        dinputs = np.zeros_like(self.image)
        num_image_channels = self.image.shape[2]  # Get the actual number of channels in the input image
        
        for image_patch, i, j in self.image_region(self.image):
            for f in range(self.num_filters):
                if self.output[i, j, f] > 0:  # ReLU derivative
                    # Accumulate gradients for the kernel
                    dkernel[f] += dvalues[i, j, f] * image_patch
                    
                    # Accumulate gradients for the inputs
                    for c in range(num_image_channels):  # Ensure alignment with input channels
                        dinputs[i:i+self.filter_size, j:j+self.filter_size, c] += (
                            dvalues[i, j, f] * self.kernel[f, :, :, c]
                        )
        
        self.dkernel = dkernel
        return dinputs


# Max-pooling layer
class maxpool3d:
    def __init__(self, filter_size):
        self.filter_size = filter_size

    def image_region(self, image):
        self.image = image
        height, width, channels = image.shape
        new_height = height // self.filter_size
        new_width = width // self.filter_size
        
        for i in range(new_height):
            for j in range(new_width):
                patch = image[i*self.filter_size:(i+1)*self.filter_size,
                              j*self.filter_size:(j+1)*self.filter_size, :]
                yield patch, i, j

    def forward(self, image):
        height, width, channels = image.shape
        self.output = np.zeros((height // self.filter_size, width // self.filter_size, channels))
        
        for patch, i, j in self.image_region(image):
            self.output[i, j, :] = np.max(patch, axis=(0, 1))
        return self.output

    def backward(self, dvalues):
        dinputs = np.zeros(self.image.shape)
        
        for patch, i, j in self.image_region(self.image):
            for c in range(patch.shape[2]):
                max_val = np.max(patch[:, :, c])
                for h in range(self.filter_size):
                    for w in range(self.filter_size):
                        if patch[h, w, c] == max_val:
                            dinputs[i*self.filter_size+h, j*self.filter_size+w, c] = dvalues[i, j, c]
        return dinputs

# Dense (fully connected) layer
class Layer_Dense:
    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2. / input_size)
        self.biases = np.zeros((1, output_size))
    
    def forward(self, inputs):
        self.inputs = inputs
        return np.dot(inputs, self.weights) + self.biases

    def backward(self, dvalues):
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinputs = np.dot(dvalues, self.weights.T)

# Cross-entropy loss function
def cross_entropy_loss(y_true, y_pred):
    n_samples = y_true.shape[0]
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    logp = -np.log(y_pred[range(n_samples), np.argmax(y_true, axis=1)])
    return np.sum(logp) / n_samples

# Initialize layers
conv1 = convolve3d(num_filters=3, filter_size=3, channels=3)
pool1 = maxpool3d(filter_size=2)
conv2 = convolve3d(num_filters=6, filter_size=3, channels=3)
pool2 = maxpool3d(filter_size=2)

# Dynamically calculate the flattened size for the dense layer
flattened_size = np.prod(pool2.forward(conv2.forward(pool1.forward(conv1.forward(X_train[0])))).shape)

dense1 = Layer_Dense(flattened_size, 64)
dense2 = Layer_Dense(64, 10)

# Function to calculate accuracy on the test set
def calculate_accuracy(X_test, Y_test):
    correct_predictions = 0
    total_predictions = X_test.shape[0]
    total_loss = 0

    for i in range(X_test.shape[0]):
        img = X_test[i]
        label = Y_test[i].reshape(1, -1)

        # Forward pass
        out = conv1.forward(img)
        out = pool1.forward(out)
        out = conv2.forward(out)
        out = pool2.forward(out)
        out_flat = out.flatten().reshape(1, -1)
        out_dense = dense1.forward(out_flat)
        out_softmax = Activations.softmax(dense2.forward(out_dense))

        # Calculate loss
        loss = cross_entropy_loss(label, out_softmax)
        total_loss += loss

        # Calculate accuracy
        predicted_label = np.argmax(out_softmax, axis=1)
        true_label = np.argmax(label, axis=1)
        if predicted_label == true_label:
            correct_predictions += 1

    # Calculate average loss and accuracy
    avg_loss = total_loss / total_predictions
    accuracy = correct_predictions / total_predictions * 100
    return avg_loss, accuracy

# After the training loop
for epoch in range(10):
    total_loss = 0  # Initialize total loss for the epoch

    for i in range(X_train.shape[0]):
        img = X_train[i]
        label = Y_train[i].reshape(1, -1)
        
        # Forward pass
        out = conv1.forward(img)
        out = pool1.forward(out)
        out = conv2.forward(out)
        out = pool2.forward(out)
        out_flat = out.flatten().reshape(1, -1)
        out_dense = dense1.forward(out_flat)
        out_softmax = Activations.softmax(dense2.forward(out_dense))

        # Calculate loss
        loss = cross_entropy_loss(label, out_softmax)
        total_loss += loss  # Accumulate loss for the epoch

        # Backward pass
        dvalues = Activations.softmax_backward(out_softmax, label)
        dense2.backward(dvalues)
        dense1.backward(dense2.dinputs)
        dpool2 = pool2.backward(dense1.dinputs.reshape(pool2.output.shape))
        dconv2 = conv2.backward(dpool2)
        dpool1 = pool1.backward(dconv2)
        dconv1 = conv1.backward(dpool1)
        
        # Update weights
        dense2.weights -= 0.01 * dense2.dweights
        dense2.biases -= 0.01 * dense2.dbiases
        dense1.weights -= 0.01 * dense1.dweights
        dense1.biases -= 0.01 * dense1.dbiases
        conv2.kernel -= 0.01 * conv2.dkernel
        conv1.kernel -= 0.01 * conv1.dkernel
    
    # Compute and display the average loss for the epoch
    average_loss = total_loss / X_train.shape[0]
    print(f"Epoch {epoch + 1}, Average Loss: {average_loss:.4f}")

    # Test the model on the test set after each epoch
    test_loss, test_accuracy = calculate_accuracy(testImages[:100] / 255, one_hot_encode(testLabels[:100], num_classes))
    print(f"Epoch {epoch + 1}, Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")
