import cv2
import os 
import matplotlib.pyplot as plt

img_path=["images/img1.jpg","images/img2.jpg","images/img3.jpg"]

images=[]
for path in img_path:
    images.append(cv2.imread(path))
    



hog=cv2.HOGDescriptor()




hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())    


for img in images:
    
    (rec,weigths)=hog.detectMultiScale(img,padding=(3,3),scale=1.05)
    
    for (x,y,w,h) in rec:
        cv2.rectangle(img, (x,y),(x+w,y+h), (0,0,255))
    
    cv2.imshow("yaya", img)
    
    if cv2.waitKey(0) & 0xFF == ord("q"): continue

cv2.destroyAllWindows()    