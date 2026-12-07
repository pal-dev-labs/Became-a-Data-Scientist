
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

image = cv.imread('/Users/giando/Research/OpenCV/cat2.jpeg')
image = cv.cvtColor(image, cv.COLOR_BGR2RGB) 

type(image)

image.shape



cv.imshow("Cat",image)
key = cv.waitKey(1) & 0xFF
if key == ord("q"):
   break

cv.destroyAllWindows()


import ipywidgets as widgets
from ipywidgets import HBox, VBox


#@widgets.interact_manual(
 #   m1=(10., 40.),  m2=(10., 40.), m3=(10., 40.))
@widgets.interact(
   m1=(0, 2300),  m2=(0, 2300))

#image2 = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
def plot(m1=500, m2=500, grid=True):
    plt.imshow(image[0:m1, 0:m2, :])
   # plt.show()
    
gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
gray = cv.cvtColor(gray, cv.COLOR_GRAY2RGB)
cv.imshow("cat",gray)

blur = cv.GaussianBlur(gray, (5, 5), 0)
edges = cv.Canny(blur, 50, 150)
edges = cv.cvtColor(edges, cv.COLOR_BGR2RGB)


cv.imshow("cat",edges)

a = np.linspace(1,100,10)
a[0:10:2]
reduced_image = image[0::10, 0::10, :]
cv.imshow("reduced",reduced_image)

image2 = np.swapaxes(image, 0, 1)
cv.imshow("image2",image2)

cv.destroyAllWindows()
