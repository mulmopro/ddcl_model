import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import numpy as np
class DoubleConv(nn.Module) :
    '''
    Double Convolution and BN and ReLU
    (3x3 conv -> BN -> ReLU) ** 2
    '''
    def __init__(self, in_ch, out_ch) :
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),#(inplace = True),
            nn.Conv2d(out_ch, out_ch, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()#(inplace = True)
        )
        
    def forward(self, x) :
        return self.net(x)
    
class Down(nn.Module) :
    '''
    Combination of MaxPool2d and DoubleConv in series
    '''
    def __init__(self, in_ch, out_ch) : 
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(kernel_size = 2, stride = 2),
            DoubleConv(in_ch, out_ch)
        )
        
    def forward(self, x) :
        return self.net(x)
    
class Up(nn.Module) :
    '''
    Upsampling (by either bilinear interpolation or transpose convolutions) 
    followed by concatenation of feature map from contracting path, 
    followed by double 3x3 convolution.
    '''
    def __init__(self, in_ch, out_ch, bilinear = False) :
        super().__init__()
        self.upsample = None
        if bilinear :
            self.upsample = nn.Upsample(scale_factor = 2, mode = 'bilinear', align_corners = True)
        else : 
            self.upsample = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size = 2, stride = 2)
            
        self.conv = DoubleConv(in_ch, out_ch)
        
    def forward(self, x1, x2) :
        x1 = self.upsample(x1)
        
        # Pad x1 to the size of x2
        diff_h = x2.shape[2] - x1.shape[2]
        diff_w = x2.shape[3] - x1.shape[3]
        
        x1 = F.pad(x1, [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2])
        
        # Concatenate along the channels axis
        x = torch.cat([x2, x1], dim = 1)
        return self.conv(x)

class UNet(nn.Module) :
    def __init__(self, num_classes = 1, max_values=torch.Tensor((0.00012,35.)), bilinear = False) :
        super().__init__()
        self.bilinear = bilinear
        self.num_classes = num_classes
        self.num_features = 2
        self.max_values = max_values.reshape(1,2,1,1)

        #self.layer1 = DoubleConv(self.num_features, 64)
        self.layer1 = DoubleConv(self.num_features, 4)
        #self.layer2 = Down(64, 128)
        self.layer2 = Down(4, 8)
        self.layer3 = Down(128, 256)
        self.layer4 = Down(256, 512)
        self.layer5 = Down(512, 1024)
        
        self.layer6 = Up(1024, 512, bilinear = self.bilinear)
        self.layer7 = Up(512, 256, bilinear = self.bilinear)
        self.layer8 = Up(256, 128, bilinear = self.bilinear)
        #self.layer9 = Up(128, 64, bilinear = self.bilinear)
        self.layer9 = Up(8, 4, bilinear = self.bilinear)
        
        #self.layer10 = nn.Conv2d(64, self.num_classes, kernel_size = 1)
        self.layer10 = nn.Conv2d(4, self.num_classes, kernel_size = 1)


    def forward(self, x) :
        x=x/self.max_values
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        #x3 = self.layer3(x2)
        #x4 = self.layer4(x3)
        #x5 = self.layer5(x4)
        
        #x6 = self.layer6(x5, x4)
        #x6 = self.layer7(x6, x3)
        #x6 = self.layer8(x6, x2)
        x6 = self.layer9(x2, x1)
        
        return self.layer10(x6)
    
class SimpleConvNet(nn.Module):
    def __init__(self):
        super(SimpleConvNet, self).__init__()
        # Initialize the convolutional layers with padding=0
        self.conv1 = nn.Conv2d(in_channels=2, out_channels=16, kernel_size=3, padding=0)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=0)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=1, kernel_size=3, padding=0)
        self.activation = nn.CELU()
        self.batch_norm1 = nn.BatchNorm2d(16)
        self.batch_norm2 = nn.BatchNorm2d(32)

    def custom_pad(self, x):
        # Apply circular padding to the vertical dimension (top and bottom)
        x = F.pad(x, (0, 0, 1, 1), mode='circular')
        # Apply reflect padding to the horizontal dimension (left and right)
        x = F.pad(x, (1, 1, 0, 0), mode='reflect')
        return x

    def forward(self, x):
        # Apply custom padding before each convolutional layer
        x = self.custom_pad(x)
        x = self.activation(self.batch_norm1(self.conv1(x)))
        x = self.custom_pad(x)
        x = self.activation(self.batch_norm2(self.conv2(x)))
        x = self.custom_pad(x)
        x = self.conv3(x)
        return x
    
    
    


class MS_Net(nn.Module):
    
    def __init__(
                 self, 
                 num_scales   =  4,
                 num_features =  1, 
                 num_filters  =  2, 
                 f_mult       =  4,
                 num_layers   =  6,
                 padding_mode = "circular",
                 norm_type    = "instance",
                 activation   = "celu",
                 ):
        
        super(MS_Net, self).__init__()
        
        self.scales   = num_scales
        self.feats    = num_features
        self.filters  = num_filters
        self.num_layers = num_layers
        self.padding_mode = padding_mode
        self.norm_type = norm_type
        self.activation = activation
        
        
        self.models   = nn.ModuleList( ##checkpoint_wrapper(
                                get_trainable_models( num_scales,
                                                      num_features,
                                                      num_filters,
                                                      f_mult,
                                                      num_layers,
                                                      padding_mode,
                                                      norm_type,
                                                      activation ) ) 
                        #)
        
        
        
    def forward(self, x_list, masks):
        assert x_list[0].shape[1] == self.feats, \
        f'The number of features provided {x_list[0].shape[1]} \
            does not match with the input size {self.feats}'
            
            
        # Carry-out the first prediction (pass through the coarsest model)
        y = [ self.models[0]( x_list[0]) ]
        for scale,[ model,x ] in enumerate(zip( self.models[1:],x_list[1:] )):

            y_up = scale_tensor( y[scale], scale_factor=2 )*masks[scale]
            y.append( model( torch.cat((x,y_up),dim=1) ) + y_up )
        y[-1] = y[-1]*masks[scale+1] # multiply by the binary mask
        return y
    
    
    
def get_trainable_models(scales, features, filters, f_mult, num_layers, padding_mode, norm_type, activation):
    
    """
    Returns an array with n-trainable models (ConvNets)
    """
    
    models   = []         # empty list to store the models
    nc_in    = features   # number of inputs on the first layer
    norm     = True       # use Norm
    last_act = None       # activation function
    
    # list of number filters in each model (scale)
    num_filters = [ int(filters*f_mult**scale) for scale in range(scales) ][::-1]
    #num_filters = [ int(filters*f_mult**(scales-scale-1)) for scale in range(scales) ][::-1]
    print(f'Filters per model: {num_filters}')
   
    for it in range( scales ): # creates a model for each scale
        if it==1: nc_in+=1     # adds an additional input to the subsecuent models 
                               # to convolve the domain + previous(upscaled) result 
        models.append( get_model( nc_in    = nc_in,
                                  ncf      = num_filters[it],
                                  norm     = norm,
                                  last_act = last_act,
                                  num_layers=num_layers,
                                  padding_mode=padding_mode,
                                  norm_type=norm_type,
                                  activation=activation) )
    return models  


class get_model(nn.Module):
    def __init__(self, nc_in, ncf, norm, last_act, num_layers=6, padding_mode="circular", norm_type="instance", activation="celu"):
        super(get_model, self).__init__()
        
        # default parameters
        nc_out     = 1   # number of output channels of the last layer
        ker_size   = 3   # kernel side-lenght
        padd_size  = 1   # padding size
        ncf_min    = ncf # min number of convolutional filters
        num_layers = num_layers
        
        # first block
        self.head = ConvBlock2D( in_channel  = nc_in,
                                 out_channel = ncf,
                                 ker_size    = ker_size,
                                 padd        = padd_size,
                                 stride      = 1,
                                 norm        = norm,
                                 padding_mode=padding_mode,
                                 norm_type=norm_type,
                                 activation=activation )
        
        # body of the model
        self.body = nn.Sequential()
        for i in range( num_layers-1 ):
            new_ncf = int( ncf/2**(i+1) )
            if i==num_layers-2: norm=False  # no norm in the penultimate block
          
            convblock = ConvBlock2D( in_channel  = max(2*new_ncf,ncf_min),
                                     out_channel = max(new_ncf,ncf_min),
                                     ker_size    = ker_size,
                                     padd        = padd_size,
                                     stride      = 1,
                                     norm        = norm,
                                     padding_mode=padding_mode,
                                     norm_type=norm_type,
                                     activation=activation)
            
            self.body.add_module( f'block{i+1}', convblock )
            #self.body = checkpoint_wrapper(self.body)
        
        if last_act == 'CELU':
            self.tail = nn.Sequential(
                                    nn.Conv2d( max(new_ncf,ncf_min), nc_out,
                                               kernel_size=1,stride=1, padding=0),
                                    nn.CELU()
                                 )
        else:
            self.tail = nn.Sequential(
                            nn.Conv2d( max(new_ncf,ncf_min), nc_out, kernel_size=1,
                                       stride=1, padding=0)) # no pad needed since 1x1x1
            
    def forward(self,x):
        x = self.head(x)
        x = self.body(x)
        x = self.tail(x)
        return x




class ConvBlock2D( nn.Sequential ):
    def __init__(self, in_channel, out_channel, ker_size, padd, stride, norm, padding_mode="circular", norm_type="instance", activation="celu"):
        super(ConvBlock2D,self).__init__()
        
        #self.add_module( 'custom_pad', F.
                        
        self.add_module( 'conv',
                         nn.Conv2d( in_channel, 
                                    out_channel,
                                    kernel_size=ker_size,
                                    stride=stride,
                                    padding=padd,
                                    padding_mode = padding_mode,
                                    ) ),
        if norm == True:
            if norm_type == "instance":
                self.add_module( 'norm', nn.InstanceNorm2d( out_channel ) ),
            elif norm_type == "batch":
                self.add_module( 'norm', nn.BatchNorm2d( out_channel ) ),
        if activation == "relu":
            self.add_module( 'activation', nn.ReLU(inplace=False) )
        else:
            self.add_module( 'activation', nn.CELU( inplace=False ) )
        
        
def scale_tensor(x, scale_factor=1, mode='nearest'):
    
    
    if mode == 'nearest':
        if scale_factor<1:
            return nn.AvgPool2d(kernel_size = int(1/scale_factor))(x)
        
        elif scale_factor>1:
            for repeat in range (0, int(np.log2(scale_factor)) ):  #number of repeatsx2
                for ax in range(2,4):
                    x=x.repeat_interleave(repeats=2, axis=ax)
            return x
        
        elif scale_factor==1:
            return x
        
        else: raise ValueError(f"Scale factor not understood: {scale_factor}")
        
    else:
        NotImplemented
