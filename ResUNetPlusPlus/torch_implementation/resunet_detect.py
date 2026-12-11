# -*- coding: utf-8 -*-
"""
Created on Mon Jul 21 13:02:37 2025

@author: annisa.sugiarti
"""

import os
import sys
import numpy as np
import cv2
import torch
import torchvision.transforms.functional as Ftv

from util import inputPath, threshold_predictions


from resunetplusplus_pytorch import build_resunetplusplus as resunetpp



def inference(impath,savepath,modelfile,device,thr=0.9):
    model = resunetpp()

    model.load_state_dict(torch.load(modelfile, weights_only=True, map_location=device))
    model.to(device)
    model.eval()
    
    imfiles = inputPath(impath)
    num_samples = len(imfiles)
    
    for imfile in imfiles:
    
        filename = os.path.splitext(os.path.split(imfile)[-1])[0]
        
        img = cv2.imread(imfile)
        img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
                
        img = img/255.0
        
        imgtensor = Ftv.to_tensor(Ftv.to_pil_image(img))
        imgtensor = imgtensor.unsqueeze(0)
        imgcuda = imgtensor.to(device)
      
        with torch.no_grad():
            newmaskcuda = model(imgcuda)
        newmask = newmaskcuda.cpu().numpy()
        if thr is not None:
            newmask = threshold_predictions(newmask,thr)
        newmask*= 255
        newmask = newmask.astype(np.uint8)
        newmask = newmask.squeeze()
        
        cv2.imwrite('%s/%s.png'%(savepath,filename),newmask)
        
