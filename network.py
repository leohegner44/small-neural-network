from PIL import Image
import numpy as np
import random as rd

class NeuronNetwork:
    def __init__(self):
        self.Weights = []
        self.Bais = []
        self.Neurons = []
        self.WeightChanges = []
        self.BaiesChanges = []
        self.Input = 0
        self.InputLatter = 0
        self.HiddenLayers = 0
        self.Answer = 0
        self.Guess = 0
        self.SampelSize = 0
        self.Sampel =  0

    def SigmoidFunction(self, x):

        y = 1 / ( 1 + np.exp(-x))
        return y

    def DerivativeSigmoidFunction(self, x):
        y = self.SigmoidFunction(x)*(1-self.SigmoidFunction(x))
        return y

    def BuildWeightsBaises(self, inputs, Hiddenlayers, SampelSize):

        #building the weights and baises between the inputs and the first hidden layer
        self.SampelSize = SampelSize
        Hiddenlayers = np.insert(Hiddenlayers,0,inputs)
        self.HiddenLayers = Hiddenlayers
        #building weights and baises between the hidden layers
        for i in range(len(Hiddenlayers)-1):
            WeightChange = np.zeros((self.HiddenLayers[len(self.HiddenLayers)-2-i],self.HiddenLayers[len(self.HiddenLayers)-1-i],self.SampelSize))
            self.WeightChanges.append(WeightChange)
            BaisChanges = np.zeros((self.HiddenLayers[len(self.HiddenLayers)-1-i],self.SampelSize))
            self.BaiesChanges.append(BaisChanges)
            Weights =  np.random.uniform(-0.5,0.5,(Hiddenlayers[1+i],Hiddenlayers[i]))
            self.Weights.append(Weights)
            Bais = np.zeros((Hiddenlayers[i+1]))
            self.Bais.append(Bais)
        print ("\n\nsuccessfully build weights and baises\n")

    def GetAlphaValus(self,png):
        
        #accessing the image and the indevidual pixl values
        picture = Image.open(png)
        PixlValalus =  list(picture.getdata())
    
        #filtering and simplification the alpha values
        x = 0
        AlphaValus = np.array(([PixlValalus[0][3]/255]))
        for x in range (len(PixlValalus)-1):
            AlphaValus =np.append(AlphaValus,PixlValalus[x+1][3]/255)

        print("got alphaValus")
        return AlphaValus

    def Evaluate(self,image):
        self.Neurons = []
        self.Neurons.append(image)
        for i in range(len(self.HiddenLayers)-1):
            Neurons = self.SigmoidFunction(np.sum(self.Neurons[i] * self.Weights[i], axis = 1) + self.Bais[i])
            self.Neurons.append(Neurons)
        self.Guess = self.Neurons[len(self.Neurons)-1]
        print("the guess is\n",self.Neurons[len(self.Neurons)-1])

    def Backpropagate (self):
        self.Answer = np.zeros(self.HiddenLayers[len(self.HiddenLayers)-1])
        self.Answer[self.InputLatter] = 1

        cost = 2*(self.Answer-self.Guess)
        for l in range(len(self.HiddenLayers)-1):
            Answer = np.zeros((self.HiddenLayers[len(self.HiddenLayers)-2-l],self.HiddenLayers[len(self.HiddenLayers)-1-l]))
            cost = cost * self.DerivativeSigmoidFunction(np.sum(self.Neurons[len(self.Neurons)-2-l] * self.Weights[len(self.Weights)-1-l], axis = 1)+self.Bais[len(self.Bais)-1-l])

            for n in range (self.HiddenLayers[len(self.HiddenLayers)-2-l]):
                for q in range (self.HiddenLayers[len(self.HiddenLayers)-1-l]):
                    self.WeightChanges[l][n][q][self.Sampel] = cost[q] * self.Neurons[len(self.Neurons)-2-l][n]
                    self.BaiesChanges[l][q][self.Sampel] = cost[q]
                    Answer[n][q] = cost[q] * self.Weights[len(self.Weights)-1-l][q][n]
            cost = np.sum(Answer, axis = 1)
        print ("AAAAAAAAAAAAAAAAAAAAA",np.sum((self.Answer-self.Guess)*(self.Answer-self.Guess)))

    def WeightBaiesAdjustmens(self):
        for a in range (len(self.HiddenLayers)-1):
            BaiesChanges = np.sum(self.BaiesChanges[a], axis = 1)/self.SampelSize
            self.Bais[len(self.Bais)-1-a] = self.Bais[len(self.Bais)-1-a] + BaiesChanges*0.5
            for w in range (self.HiddenLayers[len(self.HiddenLayers)-2-a]):
                WeightChanges = np.sum(self.WeightChanges[a][w],axis = 1)/self.SampelSize
                for r in range (self.HiddenLayers[len(self.HiddenLayers)-1-a]):
                    self.Weights[len (self.Weights)-1-a][r][w] = self.Weights[len (self.Weights)-1-a][r][w] + WeightChanges[r]*0.5

    def setImage(self):
        self.InputLatter = rd.randint(0,self.HiddenLayers[len(self.HiddenLayers)-1]-1)
        Iamge = rd.randint (0,8000)
        self.Input = self.GetAlphaValus("dataset//" + str(self.InputLatter) + "//" + str(self.InputLatter) + "//" + str(Iamge) + ".png")
        print ("Image set to", self.InputLatter, Iamge)


    def Training(self, SampelSize):
        self.SampelSize = SampelSize
        for i in range(self.SampelSize):
            self.Sampel = i
            self.setImage()
            self.Evaluate(self.Input)
            self.Backpropagate()
        self.WeightBaiesAdjustmens()


N1 = NeuronNetwork()

Hiddenlayers = np.array ([20,15,10])
N1.BuildWeightsBaises(784, Hiddenlayers, 80)
for i  in range (50000):
    print(i)
    N1.Training(80)
N1.Evaluate(N1.GetAlphaValus("dataset//6//6//10708.png"))