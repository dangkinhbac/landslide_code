import tensorflow as tf
from tensorflow.keras import layers, backend, Model, utils
from tensorflow.keras.optimizers import Adam, Adamax, Adagrad, Nadam, RMSprop, SGD
import os, sys
import numpy as np
import glob
import rasterio


def Xception(img_input):
    channel_axis = 1 if backend.image_data_format() == 'channels_first' else -1
    x = layers.Conv2D(32, (3, 3), strides=(2, 2), use_bias=False, name='block1_conv1')(img_input)
    x = layers.BatchNormalization(axis=channel_axis, name='block1_conv1_bn')(x)
    x = layers.Activation('relu', name='block1_conv1_act')(x)
    x = layers.Conv2D(64, (3, 3), use_bias=False, name='block1_conv2')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block1_conv2_bn')(x)
    x = layers.Activation('relu', name='block1_conv2_act')(x)

    residual = layers.Conv2D(128, (1, 1), strides=(2, 2), padding='same', use_bias=False)(x)
    residual = layers.BatchNormalization(axis=channel_axis)(residual)

    x = layers.SeparableConv2D(128, (3, 3), padding='same', use_bias=False, name='block2_sepconv1')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block2_sepconv1_bn')(x)
    x = layers.Activation('relu', name='block2_sepconv2_act')(x)
    x = layers.SeparableConv2D(128, (3, 3), padding='same', use_bias=False, name='block2_sepconv2')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block2_sepconv2_bn')(x)

    x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same', name='block2_pool')(x)
    x = layers.add([x, residual])

    residual = layers.Conv2D(256, (1, 1), strides=(2, 2), padding='same', use_bias=False)(x)
    residual = layers.BatchNormalization(axis=channel_axis)(residual)

    x = layers.Activation('relu', name='block3_sepconv1_act')(x)
    x = layers.SeparableConv2D(256, (3, 3), padding='same', use_bias=False, name='block3_sepconv1')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block3_sepconv1_bn')(x)
    x = layers.Activation('relu', name='block3_sepconv2_act')(x)
    x = layers.SeparableConv2D(256, (3, 3), padding='same', use_bias=False, name='block3_sepconv2')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block3_sepconv2_bn')(x)

    x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same', name='block3_pool')(x)
    x = layers.add([x, residual])

    residual = layers.Conv2D(728, (1, 1), strides=(2, 2), padding='same', use_bias=False)(x)
    residual = layers.BatchNormalization(axis=channel_axis)(residual)

    x = layers.Activation('relu', name='block4_sepconv1_act')(x)
    x = layers.SeparableConv2D(728, (3, 3), padding='same', use_bias=False, name='block4_sepconv1')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block4_sepconv1_bn')(x)
    x = layers.Activation('relu', name='block4_sepconv2_act')(x)
    x = layers.SeparableConv2D(728, (3, 3), padding='same', use_bias=False, name='block4_sepconv2')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block4_sepconv2_bn')(x)

    x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same', name='block4_pool')(x)
    x = layers.add([x, residual])

    for i in range(8):
        residual = x
        prefix = 'block' + str(i + 5)

        x = layers.Activation('relu', name=prefix + '_sepconv1_act')(x)
        x = layers.SeparableConv2D(728, (3, 3), padding='same', use_bias=False, name=prefix + '_sepconv1')(x)
        x = layers.BatchNormalization(axis=channel_axis, name=prefix + '_sepconv1_bn')(x)
        x = layers.Activation('relu', name=prefix + '_sepconv2_act')(x)
        x = layers.SeparableConv2D(728, (3, 3), padding='same', use_bias=False, name=prefix + '_sepconv2')(x)
        x = layers.BatchNormalization(axis=channel_axis, name=prefix + '_sepconv2_bn')(x)
        x = layers.Activation('relu', name=prefix + '_sepconv3_act')(x)
        x = layers.SeparableConv2D(728, (3, 3), padding='same', use_bias=False, name=prefix + '_sepconv3')(x)
        x = layers.BatchNormalization(axis=channel_axis, name=prefix + '_sepconv3_bn')(x)

        x = layers.add([x, residual])

    residual = layers.Conv2D(1024, (1, 1), strides=(2, 2), padding='same', use_bias=False)(x)
    residual = layers.BatchNormalization(axis=channel_axis)(residual)

    x = layers.Activation('relu', name='block13_sepconv1_act')(x)
    x = layers.SeparableConv2D(728, (3, 3), padding='same', use_bias=False, name='block13_sepconv1')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block13_sepconv1_bn')(x)
    x = layers.Activation('relu', name='block13_sepconv2_act')(x)
    x = layers.SeparableConv2D(1024, (3, 3), padding='same', use_bias=False, name='block13_sepconv2')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block13_sepconv2_bn')(x)

    x1 = x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same', name='block13_pool')(x)
    x = layers.add([x, residual])

    x = layers.SeparableConv2D(1536, (3, 3), padding='same', use_bias=False, name='block14_sepconv1')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block14_sepconv1_bn')(x)
    x = layers.Activation('relu', name='block14_sepconv1_act')(x)

    x = layers.SeparableConv2D(2048, (3, 3), padding='same', use_bias=False, name='block14_sepconv2')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block14_sepconv2_bn')(x)
    x = layers.Activation('relu', name='block14_sepconv2_act')(x)
    return x1, x

def Conv(inputs, n_filters=64, kernel=(2, 2), strides=1, activation='relu', padding='valid',bn = True, pooling = False):
    if pooling:
        inputs = layers.AveragePooling2D(pool_size=(1,1), padding='same')(inputs)
    inputs = layers.Conv2D(n_filters, kernel_size= kernel, strides = strides, padding=padding)(inputs)
    if bn:
        inputs = layers.BatchNormalization()(inputs)
    inputs = layers.Activation(activation)(inputs)
    return inputs

def ARM(inputs, n_filters):
    arm = Conv(inputs, n_filters=n_filters, kernel=(1, 1), activation='sigmoid', pooling = True)
    arm = layers.multiply([inputs, arm])
    return arm

def FFM(input_sp, input_cp, num_classes):
    ffm = layers.Concatenate(axis=-1)([input_sp, input_cp])
    conv = Conv(ffm, n_filters=num_classes, kernel=(3, 3), strides=2, padding='same')

    conv_1 = Conv(conv, n_filters=num_classes, kernel=(1,1), pooling= True, bn=False)
    conv_1 = Conv(conv_1, n_filters=num_classes, kernel=(1,1), activation='sigmoid', bn=False)

    ffm = layers.multiply([conv, conv_1])
    ffm = layers.Add()([conv, ffm])
    return ffm

def SpatialPath(inputs):
    inputs = Conv(inputs, n_filters=64, strides=2)
    inputs = Conv(inputs, n_filters=128, strides=2)
    inputs = Conv(inputs, n_filters=256, strides=2)
    return inputs

def ContextPath(inputs):
    layer_13, layer_14 = Xception(inputs)
    tail_avg = layers.GlobalAveragePooling2D()(layer_14)
    feature1 = ARM(layer_13, 1024)
    feature2 = ARM(layer_14, 2048)    
    feature2 = layers.multiply([feature2, tail_avg])
    feature1 = layers.UpSampling2D(size=4, interpolation='bilinear')(feature1)
    feature2 = layers.UpSampling2D(size=4, interpolation='bilinear')(feature2)
    context_features = layers.Concatenate(axis=-1)([feature1, feature2])
    return context_features, feature1, feature2

def BiSeNet(input_shape, num_class):
    inputs = tf.keras.Input(shape=input_shape)
    sp_out = SpatialPath(inputs)
    cp_out, feature1, feature2 = ContextPath(inputs)
    ffm = FFM(sp_out, cp_out, num_class)
    outputs = layers.UpSampling2D(size=(16,16), interpolation='bilinear')(ffm)
    outputs = layers.Conv2D(num_class,(1,1), name='feature_total')(outputs)
    feature1_sup=layers.Conv2D(num_class,(1,1))(feature1)
    feature2_sup=layers.Conv2D(num_class,(1,1))(feature2)
    feature1_sup=layers.UpSampling2D(size=8, interpolation='bilinear', name='feature1')(feature1_sup)
    feature2_sup=layers.UpSampling2D(size=8, interpolation='bilinear', name='feature2')(feature2_sup)
    model = Model(inputs=[inputs], outputs=[outputs,feature1_sup,feature2_sup])
    optimizer=Nadam(lr=1e-4)
    CCE = tf.keras.losses.CategoricalCrossentropy(from_logits=True)
    model.compile(optimizer, loss={'feature_total':CCE, 'feature1':CCE, 'feature2':CCE}, metrics=['accuracy'])
    model.summary()
    return model

class DataParser():
    def __init__(self, type, path_image, path_label, batch_size, num_class):
        self.path_img = path_image
        self.path_lab = path_label
        self.num_class = num_class
        self.annotations = os.listdir(self.path_img)
        np.random.shuffle(self.annotations)
        self.batch_size_train = batch_size
        self.training_ids = self.annotations[:int(len(self.annotations)* 0.8)] if type == "train" else self.annotations[int(len(self.annotations)* 0.8):]
        self.steps_per_epoch = int(len(self.training_ids)//self.batch_size_train)
        self.augmentations = [self.flip_ud, self.flip_lr, self.rot90]

    def generate_minibatches(self):
        while True:
            np.random.shuffle(self.training_ids)
            for i in range(self.steps_per_epoch):
                batch_ids=self.training_ids[i*self.batch_size_train:(i+1)*self.batch_size_train]

                ims, ems = self.get_batch(batch_ids)
                yield(ims, [ems,ems,ems])


    def get_batch(self, batch):
        images = []
        edgemaps = []
        for img_list in batch:
            im = np.load(os.path.join(self.path_img, img_list)).transpose(1,2,0)
            em = np.load(os.path.join(self.path_lab, img_list)).transpose(1,2,0)

            im = np.array(im/255.0, dtype=np.float32)
            em = tf.one_hot(em[...,0], self.num_class)  
            for f in self.augmentations:
                if np.random.uniform()<0.20:
                    im, em=f(im, em)

            images.append(im)
            edgemaps.append(em)
        images   = np.asarray(images)
        edgemaps = np.asarray(edgemaps)

        return images, edgemaps

    def flip_ud(self, im, em):
        return np.flipud(im), np.flipud(em)

    def flip_lr(self, im, em):
        return np.fliplr(im), np.fliplr(em)

    def rot90(self, im, em):
        return np.rot90(im), np.rot90(em)

    def blur(self, im, em):
        return cv2.GaussianBlur(im,(5,5),0), em
    
    def __len__(self):
        return self.steps_per_epoch

if __name__ == '__main__':
    import time
    x = time.time()
    num_class = 5
    path_img = os.path.abspath(sys.argv[1])
    path_lab = os.path.abspath(sys.argv[2])
    log_dir = os.path.abspath(sys.argv[3])
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    callbacks = [
    tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=0, write_graph=True, write_images=False),
    tf.keras.callbacks.ModelCheckpoint(os.path.join(log_dir, "model{epoch:02d}.h5"), verbose=1, save_weights_only=True, save_best_only=True),
    ]
    model = BiSeNet((256,256,3), num_class)
    batch_size = 64
    traindata = DataParser('train', path_img, path_lab, batch_size, num_class)
    testdata = DataParser('test', path_img, path_lab, batch_size, num_class)
    
    model.fit_generator(
        traindata.generate_minibatches(),
        epochs=200,
        callbacks=callbacks,
        steps_per_epoch = len(traindata),
        validation_data=testdata.generate_minibatches(),
        validation_steps= len(testdata)
    )
    print((time.time()-x)/60)