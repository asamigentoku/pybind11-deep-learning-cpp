import numpy as np
import matplotlib.pyplot as plt
from sympy.physics.quantum.pauli import SigmaPlus

class Sigmoid:
    def __init__(self):
        self.params,self.grads=[],[]
        self.out=None
    def forward(self,x):
        out=1/(1+np.exp(-x))
        self.out=out
        return out
    def backward(self,dout):
        dx=dout*self.out*(1-self.out)
        return dx

class Affine:
    def __init__(self,W,b):
        self.params=[W,b]
        self.grads=[np.zeros_like(W),np.zeros_like(b)]
        self.x=None
    def forward(self,x):
        W,b=self.params
        out=np.dot(x,W)+b
        self.x=x
        return out
    def backward(self,dout):
        W,b=self.params
        #xの値によってどれだけ損失関数Lを減らせたか
        dx=np.dot(dout,W.T)#Tは転置行列 dout=dL/dxで yの変化量にWをかけるとxの変化量が出る
        #Wの値によってどれだけ損失関数Lを減らせたか
        dW=np.dot(self.x.T,dout)
        db=np.sum(dout,axis=0)
        self.grads[0][...]=dW
        self.grads[1][...]=db
        #xの値によってどれだけLを減らせたかを算出
        return dx

class CrossEntropyLoss:
    def __init__(self):
        self.loss=None
        self.x=None#出力データ
        self.t=None#教師データ

    def forward(self,x,t):
        self.x=x
        self.t=t
        #xとyの正当確率からエントロピーを作成
        self.loss=cross_entropy_error(x,self.t)
        return self.loss

    def backward(self,dout=1):
        batch_size=self.t.shape[0]
        dx=((self.x-self.t)/(self.x*(1-self.x))*dout)/batch_size
        #/batch_sizeは平均を取るため
        return dx

def cross_entropy_error(y,t):
    #あっている時の損失関数をマイナスで取ることにより、これらがどれだけ間違いを減らせたか
    return -np.sum(t*np.log(y)+(1-t)*np.log(1-y))/batch_size


class OneLayerNet():
    def __init__(self,input_size,output_size):
        W1=np.random.randn(input_size,output_size)
        b1=np.zeros(output_size)

        self.layers=[
            Affine(W1,b1),
            Sigmoid()
        ]
        self.initialize()

    def initialize(self):
        self.loss_layer=CrossEntropyLoss()
        self.params,self.grads=[],[]

        for layer in self.layers:
            self.params+=layer.params
            self.grads+=layer.grads

    def predict(self,x):
        for layer in self.layers:
            x=layer.forward(x)
        return x

    #これはもし二層ある場合それぞれの結果を伝播する
    def forward(self,x,t):
        score=self.predict(x)
        loss=self.loss_layer.forward(score,t)
        return loss

    def backward(self,dout=1):
        #xの時のどれだけ誤差を減らせることがd系たか
        dout=self.loss_layer.backward(dout)
        for layer in reversed(self.layers):
            dout=layer.backward(dout)
        return dout

class TwoLayerNet(OneLayerNet):
    def __init__(self,input_size,hidden_size,output_size):
        W1 = np.random.randn(input_size,hidden_size)
        b1 = np.zeros(hidden_size)
        W2 = np.random.randn(hidden_size, output_size)
        b2 = np.zeros(output_size)

        self.layers = [
            Affine(W1, b1),
            Sigmoid(),
            Affine(W2, b2),
            Sigmoid()
        ]
        self.initialize()

# Stochastic Gradient Descent
class SGD:
    def __init__(self,lr=0.01):
        self.lr=lr
    def update(self,params,grads):
        for i in range(len(params)):
            params[i]-=self.lr*grads[i]
            #勾配に伴い値を減少

#and
def load_and_data():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    t = np.array([[0], [0], [0], [1]])
    return x,t

#or
def load_or_data():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]) # 入力
    t = np.array([[0], [1], [1], [1]]) # 正解出力
    return x, t

#or
def load_xor_data():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]) # 入力
    t = np.array([[0], [1], [1], [0]]) # 正解出力
    return x, t

#学習開始
max_epoch=1000
batch_size=4
hidden_size=4
learning_rate=1

#x,t=load_and_data()
x, t = load_xor_data()
#x, t = load_or_data()
data_size=len(x)
#model=OneLayerNet(input_size=2,output_size=1)
model =TwoLayerNet(input_size = 2, hidden_size =
hidden_size, output_size = 1)
optimizer=SGD(learning_rate)

#データを何回に分けて処理をするか
max_iters=data_size//batch_size
loss_list=[]

for epoch in range(max_epoch):
    idx=np.random.permutation(data_size)
    x=x[idx]
    t=t[idx]
    for iters in range(max_iters):
        #分けた時のデータを取得
        #データを分けて分析を行うことで計算も効率的だし、少しずつ変更に適応できる
        batch_x=x[iters*batch_size:(iters+1)*batch_size]
        batch_t=t[iters*batch_size:(iters+1)*batch_size]

        loss=model.forward(batch_x,batch_t)
        model.backward()
        optimizer.update(model.params, model.grads)
        print('| epoch %d | iter %d / % d | loss %.2f'% (epoch + 1, iters + 1, max_iters, loss))
        loss_list.append(loss)

plt.plot(np.arange(len(loss_list)), loss_list, label='train')
plt.xlabel('iterations (x10)')
plt.ylabel('loss')
plt.show()

