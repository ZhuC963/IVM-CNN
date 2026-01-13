import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, Flatten, Concatenate
from tensorflow.keras.layers import Conv2D, MaxPooling2D,AveragePooling2D
from tensorflow.keras.layers import Conv1D, MaxPooling1D,AveragePooling1D,Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import regularizers, Model, Input

# 自定义层：将物理损失添加到总损失
class PhysicsLossLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        y_pred, ivm_input,dist_input = inputs  # 解包输入：[模型输出, IVM值]
        # 计算物理损失
        physics_loss = tf.reduce_mean(tf.multiply(dist_input,tf.square(ivm_input - y_pred)))
        # 添加物理损失到总损失（权重dist_input）
        self.add_loss(physics_loss) #main_loss=main_loss+p*phsics_loss
        self.add_metric(physics_loss, name="physics_loss", aggregation="mean")
        return y_pred  # 返回模型输出（保持输出不变）


def define_model(xx_train):

    # channel 1
    #model_1=Sequential()
    In_1 = Input(shape=(xx_train.shape[1], xx_train.shape[2], 1))
    model_1 = Conv2D(filters=32,strides=1,kernel_size=4, activation='relu')(In_1)
    model_1= MaxPooling2D(pool_size=2)(model_1)
    model_1= Conv2D(filters=8, kernel_size=4,strides=1, activation='relu')(model_1)
    model_1 = MaxPooling2D(pool_size=2)(model_1)
    model_1= Flatten()(model_1)
    # channel 2
    In_2 = Input(shape=(xx_train.shape[1], xx_train.shape[2], 1))
    model_2 = Conv2D(filters=32, kernel_size=4, strides=1,activation='relu')(In_2)
    model_2 = MaxPooling2D(pool_size=2)(model_2)
    model_2 = Conv2D(filters=8, kernel_size=4, strides=1,activation='relu')(model_2)
    model_2 = MaxPooling2D(pool_size=2)(model_2)
    model_2 = Flatten()(model_2)
    # channel 3
    In_3 = Input(shape=(xx_train.shape[1],xx_train.shape[2],1)) #shape
    model_3 = Conv2D(filters=32, kernel_size=4, strides=1,activation='relu')(In_3)
    model_3 = MaxPooling2D(pool_size=2)(model_3)
    model_3 = Conv2D(filters=8, kernel_size=4, strides=1,activation='relu')(model_3)
    model_3 = MaxPooling2D(pool_size=2)(model_3)
    model_3 = Flatten()(model_3)
    #channel 4
    In_5 = Input(shape=(xx_train.shape[1], xx_train.shape[2], 1))  # shape
    model_5 = Conv2D(filters=32, kernel_size=4, strides=1, activation='relu')(In_5)
    model_5 = MaxPooling2D(pool_size=2)(model_5)
    model_5 = Conv2D(filters=8, kernel_size=4, strides=1, activation='relu')(model_5)
    model_5 = MaxPooling2D(pool_size=2)(model_5)
    model_5 = Flatten()(model_5)
    # node 4
    In_4 = Input(shape=(4))#shape
    model_4 = Flatten()(In_4)
    # IVM值
    inputs_physics= Input(shape=(1))
    inputs_dist = Input(shape=(1))


    merged = Concatenate()([model_1, model_2, model_3,model_5,model_4]) #merged
    dense1 = Dense(256, activation='relu', use_bias=True)(merged)
    dense1 = Dropout(0.5)(dense1)
    output = Dense(1, use_bias=True)(dense1)
    # 添加物理损失层
    output_with_physics = PhysicsLossLayer()([output, inputs_physics, inputs_dist])
    model = Model(inputs=[In_1,In_2,In_3,In_5,In_4,inputs_physics,inputs_dist], outputs=output_with_physics)
    # compile
    adam1 = Adam(learning_rate=0.0001)
    model.compile(
        optimizer=adam1,
        # 正确：损失函数作用在输出层 'physics_loss_layer'
        loss={'physics_loss_layer': 'mean_squared_error'},
        # 监控物理损失指标（从自定义层中定义的指标）
        metrics={'physics_loss_layer': ['mse', 'mae']}
    )
    return model