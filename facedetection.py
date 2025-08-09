import cv2
import matplotlib.pyplot as plt

#https://github.com/opencv/opencv/tree/master/data/haarcascades

einstein=cv2.imread("images/einstein.jpg",0)
plt.figure(),plt.imshow(einstein,cmap="gray"),plt.axis("off"),plt.show()


face_cascade=cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

face_rect=face_cascade.detectMultiScale(einstein)

for (x,y,w,h) in face_rect:
    cv2.rectangle(einstein, (x,y),(x+w,y+h), (255,255,255),10)

plt.figure(),plt.imshow(einstein,cmap="gray"),plt.axis("off"),plt.show()


barcelona=cv2.imread("images/barcelona.jpg",0)
plt.figure(),plt.imshow(barcelona,cmap="gray"),plt.axis("off"),plt.show()

face_rect=face_cascade.detectMultiScale(barcelona,minNeighbors=7)

for (x,y,w,h) in face_rect:
    cv2.rectangle(barcelona, (x,y),(x+w,y+h), (255,255,255),6)

plt.figure(),plt.imshow(barcelona,cmap="gray"),plt.axis("off"),plt.show()    




cap=cv2.VideoCapture(0)

if not cap.isOpened():
    print("kamera Bulunamadi")
    

while True:
    suc,frame=cap.read()
    if not suc:
        print("frame bulunamadi")
        break
    
    cv2.imshow("video", frame)
    
    box=face_cascade.detectMultiScale(frame,minNeighbors=7)
    
    for (x,y,w,h) in box:
        
        cv2.rectangle(frame, (x,y),(x+w,y+h), (255,255,255),6)
    cv2.imshow("Detect face", frame)    
    
    
    
    if cv2.waitKey(1) & 0xFF == ord("q"): 
        cv2.destroyAllWindows()
        break
    
cv2.destroyAllWindows()    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    