# this is for wrapping the customized layer
import torch
from torch.autograd import Function
from dain_cuda import import_cuda_extension, DAIN_BUILD_HINT
my_lib = import_cuda_extension('separableconvflow_cuda', DAIN_BUILD_HINT)
import warnings
#Please check how the STN FUNCTION is written :
#https://github.com/fxia22/stn.pytorch/blob/master/script/functions/gridgen.py
#https://github.com/fxia22/stn.pytorch/blob/master/script/functions/stn.py

class SeparableConvFlowLayer(Function):
    def __init__(self,filtersize):
        self.filtersize = filtersize
        warnings.warn("\nSeparable Conv Flow Layer is not precise enough for optical flow due to a divison operation")
        super(SeparableConvFlowLayer,self).__init__()

    def forward(self, input1,input2,input3):
        intBatches = input1.size(0)
        intInputDepth = input1.size(1)
        intInputHeight = input1.size(2)
        intInputWidth = input1.size(3)
        intFilterSize = min(input2.size(1), input3.size(1))
        intOutputHeight = min(input2.size(2), input3.size(2))
        intOutputWidth = min(input2.size(3), input3.size(3))

        assert(intInputHeight - self.filtersize == intOutputHeight - 1)
        assert(intInputWidth - self.filtersize == intOutputWidth - 1)
        assert(intFilterSize == self.filtersize)

        assert(input1.is_contiguous() == True)
        assert(input2.is_contiguous() == True)
        assert(input3.is_contiguous() == True)

        # output = input1.new().resize_(intBatches, intInputDepth, intOutputHeight, intOutputWidth).zero_()
        flow_ouput = torch.zeros(intBatches, 2,intOutputHeight, intOutputWidth) # as a byproduct of SepConv, but no

        # assert(input1.is_contiguous())
        # assert(input2.is_contiguous())
        self.input1 = input1.contiguous() # need to use in the backward process, so we need to cache it
        self.input2 = input2.contiguous() # TODO: Note that this is simply a shallow copy?
        self.input3 = input3.contiguous()
        if input1.is_cuda:
            self.device = torch.cuda.current_device()
        else:
            self.device = -1

        if input1.is_cuda :
            # output = output.cuda()
            flow_ouput = flow_ouput.cuda()
            err = my_lib.SeparableConvFlowLayer_gpu_forward(input1, input2,input3,flow_ouput)

        else:
            # output = torch.cuda.FloatTensor(input1.data.size())
            err = my_lib.SeparableConvFlowLayer_cpu_forward(input1, input2,input3,flow_ouput)
        if err != 0:
            print(err)
        # the function returns the output to its caller
        return flow_ouput

    #TODO: if there are multiple outputs of this function, then the order should be well considered?
    def backward(self, gradoutput):
        # print("Backward of Interpolation Layer")
        # gradinput1 = input1.new().zero_()
        # gradinput2 = input2.new().zero_()
        gradinput1 = torch.zeros(self.input1.size()) # the input1 has zero gradient because flow backprop. nothing to gradinput1
        gradinput2 = torch.zeros(self.input2.size())
        gradinput3 = torch.zeros(self.input3.size())
        if self.input1.is_cuda:
            # print("CUDA backward")
            gradinput1 = gradinput1.cuda(self.device)
            gradinput2 = gradinput2.cuda(self.device)
            gradinput3 = gradinput3.cuda(self.device)

            # the input1 image should not require any gradients
            # print("Does input1 requires gradients? " + str(self.input1.requires_grad))

            # err = my_lib.SeparableConvFlowLayer_gpu_backward(self.input1,self.input2,self.input3, gradoutput,gradinput1,gradinput2,gradinput3)
            err = my_lib.SeparableConvFlowLayer_gpu_backward(self.input1,self.input2,self.input3, gradoutput,gradinput1,gradinput2,gradinput3)
            if err != 0 :
                print(err)

        else:
            # print("CPU backward")
            # print(gradoutput)
            # print(err)
            # err = my_lib.SeparableConvFlowLayer_cpu_backward(self.input1, self.input2, self.input3, gradoutput, gradinput1, gradinput2, gradinput3)
            err = my_lib.SeparableConvFlowLayer_cpu_backward(self.input1, self.input2, self.input3, gradoutput, gradinput1, gradinput2, gradinput3)

            if err != 0 :
                print(err)
            # print(gradinput1)
            # print(gradinput2)

        # print(gradinput1)

        return gradinput1, gradinput2,gradinput3