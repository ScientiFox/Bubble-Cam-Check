#Basic imports
import math,time,random
import cv2
import glob
import numpy as np
import imutils
import threading

#Open the camera stream
cap = cv2.VideoCapture(cv2.CAP_DSHOW)

# Check if the webcam is opened correctly
if not cap.isOpened():
    raise IOError("Cannot open webcam")

#Set the auto focus temporarily
cap.set(cv2.CAP_PROP_AUTOFOCUS,1.0)

#Autofocus loop- focuses at outset, then locks focal depth
auto_cntr = 0
while auto_cntr < 35:
    #Displays stream during focusing
    ret, frame = cap.read()
    cv2.imshow('image', frame)
    c = cv2.waitKey(1)
    if auto_cntr%33 == 0:
        print("focusing" + "."*int(auto_cntr/33))
    auto_cntr+=1

#Lock focal depth
cap.set(cv2.CAP_PROP_AUTOFOCUS,0.0)

data_writes = []

#Main loop
while True:

    #Grab a camera frame
    ret, frame_o = cap.read()

    #Convert to grayscale
    frame_bw = cv2.cvtColor(frame_o,cv2.COLOR_BGR2GRAY)

    #Filter out reflection areas
    frame_nrf = 1.0*(frame_bw <= 200)

    #Get the point for the center of the image
    ptc = (int(np.shape(frame_o)[1]/2),int(np.shape(frame_o)[0]/2))

    #Make the sample region mask- 150 px circle about center point
    sample_mask = np.zeros(np.shape(frame_bw))
    cv2.circle(sample_mask,ptc,150,1.0,-1)

    #Make the center measurement region- 100 px circle about center point
    center_circle = np.zeros(np.shape(frame_bw))
    cv2.circle(center_circle,ptc,100,1.0,-1)

    #Filter out reflection from measurement area
    center_circle = center_circle*frame_nrf

    #Mask the grayscale image w/ the sample area and non-reflection areas
    frame_bw_samp = sample_mask*frame_bw*frame_nrf

    #Filter out contrast areas- 15% over the average works well
    samp_gam = frame_bw_samp/255.0
    samp_th = 1.15*np.sum(samp_gam)/np.sum(1.0*(samp_gam>0.0))

    #Binary threshold image of contrast regions
    samp_gam = 1.0*(samp_gam>samp_th)

    #Get contours in thresholded sample image
    conts, hierarchy = cv2.findContours(image=np.array(255*samp_gam,dtype=np.uint8), mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_NONE)

    #Process contours to extract ROIs
    cont_filt = [] #Selected ROI contours
    cont_props = [] #Properties of selecte ROIs
    for a in conts:
        #Get min bounding box and image moments
        rect = cv2.minAreaRect(a)
        M = cv2.moments(a)

        #If 0-mass, it's a vacuous contour, but that counts (small bubbles)
        if M['m00']==0.0:
            area = len(a)   #Area is just the contour points
            com = np.sum(a,axis=0)/area #COM is the average of the points
            com_x = com[0][1]
            com_y = com[0][0]
        #If not 0-mass, use moment properties
        else:
            area = M['m00']
            com_x = M['m01']/area
            com_y = M['m10']/area

        #Distance from image center- include inner circle for actual counts
        #   *because of imaging properties- more accurate focus in center
        dist = ((com_x-ptc[1])**2+(com_y-ptc[0])**2)**0.5

        #Select out contours that are w/i 100 px of center (for ideal sampling)
        #   and w/ area less than 50 px (bubbles are typically 1 to 30 px) other
        #   defects or reflections are larger
        if dist < 100 and area < 50:
            cont_filt = cont_filt + [a]
            cont_props = cont_props + [[area]] #currently only property is area

    #Count the number of observed bubbles in the sample
    spot_count = len(cont_filt)

    #Get the total pixel area filled by bubbles in sample area
    area_sum = sum([a[0] for a in cont_props])

    #If there's some areas found, do metrics
    if spot_count > 0:
        spot_areas = area_sum/spot_count #Average size of bubbles

        #Calc. % of area in sample filled w/ bubbles
        sample_area = np.sum(center_circle)
        coverage = area_sum/sample_area

        #Find largest size bubble in sample area
        #   *rarely but sometimes another defect
        max_area = max([a[0] for a in cont_props])

    else:
        #Otherwise nothing found
        spot_areas = 0
        sample_area = 0
        coverage = 0
        max_area = 0

    '''
    #Defect counts generally >100, <25 is normal image noise, so no sample
    if (spot_count > 25):
        #Print out measured values
        print(spot_count,round(spot_areas,3),str(round(100*coverage,2))+"%",max_area)
    else:
        #Note that no sample detected
        print("No Read")
    '''
    
    #Prep the display image
    im_o = np.zeros(np.shape(frame_o)) #Base image

    #Output frames- color outer, filtered inner circles
    im_o[:,:,0] = samp_gam + (1.0-sample_mask)*frame_nrf*frame_o[:,:,0]/255.0
    im_o[:,:,1] = (1.0-sample_mask)*frame_nrf*frame_o[:,:,1]/255.0
    im_o[:,:,2] = center_circle + (1.0-sample_mask)*frame_nrf*frame_o[:,:,2]/255.0

    #Points for image center crosshairs
    pt1 = (int(np.shape(frame_o)[1]/2-10),int(np.shape(frame_o)[0]/2))
    pt2 = (int(np.shape(frame_o)[1]/2+10),int(np.shape(frame_o)[0]/2))
    pt3 = (int(np.shape(frame_o)[1]/2),int(np.shape(frame_o)[0]/2-10))
    pt4 = (int(np.shape(frame_o)[1]/2),int(np.shape(frame_o)[0]/2+10))

    #Draw the crosshairs
    cv2.line(im_o,pt1,pt2,(0.0,1.0,1.0),2)
    cv2.line(im_o,pt3,pt4,(0.0,1.0,1.0),2)

    #Draw the inner measurement area boundary
    cv2.circle(im_o,ptc,100,(0.0,1.0,1.0),1)

    #Readability backdrop for visual display of measurements
    cv2.rectangle(im_o,(40,35),(215,115),(0.0,0.0,0.0),-1)
    cv2.rectangle(im_o,(40,35),(215,115),(1.0,0.0,1.0),2)

    #To show if a sample is detected (i.e. count > noise limit)
    if (spot_count > 25):

        #Display measures feature values
        cv2.putText(im_o,"Count: "+str(spot_count),(50,50),1,1,(0.0,1.0,1.0),1)
        cv2.putText(im_o,"Av. area: "+str(round(spot_areas,3)),(50,65),1,1,(0.0,1.0,1.0),1)
        cv2.putText(im_o,"% Coverage: "+str(round(100.0*coverage,2))+"%",(50,80),1,1,(0.0,1.0,1.0),1)
        cv2.putText(im_o,"Max area: "+str(max_area),(50,95),1,1,(0.0,1.0,1.0),1)

        #Provisional classification of sample area (based on my judgement)
        if 100.0*coverage < 0.5: #%coverage < 0.5% is top quality
            cv2.putText(im_o,"Very good",(70,107),1,1,(0.0,1.0,0.0),1)
        if 1.0 > 100.0*coverage > 0.5: #0.5 to 1.0 decent
            cv2.putText(im_o,"Good",(70,107),1,1,(1.0,1.0,0.0),1)
        if 1.5 > 100.0*coverage > 1.0: #1.0 to 1.5 not great
            cv2.putText(im_o,"Poor",(70,107),1,1,(0.0,1.0,1.0),1)
        if 100.0*coverage > 1.5: #>1.5 p. bad to v. bad
            cv2.putText(im_o,"Bad",(70,107),1,1,(0.0,0.0,1.0),1)

    #Otherwise no sample detected
    else:
        cv2.putText(im_o,"No Read",(50,50),1,1,(0.0,0.0,1.0),1)

    #Last, draw the detected defect contours
    cv2.drawContours(im_o,cont_filt,-1,(0.0,1.0,0.0),1)

    #Display the image, quit w/ escape key
    cv2.imshow('image', im_o)
    c = cv2.waitKey(1)
    if c == 27:
        break
    if c == 32:
        dtime = time.localtime()
        f_name = "Time " + str(dtime.tm_year)[2:] + "/"
        f_name = f_name + str(dtime.tm_mday) + "/"
        f_name = f_name + str(dtime.tm_mon) + " "
        f_name = f_name + str(dtime.tm_hour) + ":"
        f_name = f_name + str(dtime.tm_min) + ":"
        f_name = f_name + str(dtime.tm_sec) + " "
        f_name = f_name + "Spot count: " + str(spot_count) + " "
        f_name = f_name + "Area av.: " + str(round(spot_areas,3)) + " "
        f_name = f_name + "Percent Area: " + str(round(100*coverage,2))+ "%"

        data_writes = data_writes + [f_name]

        print("Read: ",f_name)

    if c == 13:
        reads = glob.glob("Sample *.txt")
        reads = [int(fil.split(".")[0].split(" ")[1]) for fil in reads]
        if reads != []:
            N = max(reads)+1
        else:
            N = 0

        f_name = "Sample " + str(N) + ".txt"
        fil = open(f_name,mode='w')
        for dat in data_writes:
            fil.write(dat+"\n")
        fil.close()

        print("Wrote to:", f_name)
        data_writes = []

#Close image display
cv2.destroyWindow('image')






