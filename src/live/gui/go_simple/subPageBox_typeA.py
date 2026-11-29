from gui.go_advanced import chart_drawer
from gui.go_base import advanced_pyglet_groups, hit_boxes
from .scrollBar_typeA import scrollBar_typeA
from .selectionBox_typeA import selectionBox_typeA
from .selectionBox_typeB import selectionBox_typeB
from .selectionBox_typeC import selectionBox_typeC

import time
import pyglet

#GUIO - 'subPageBox_typeA' ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class subPageBox_typeA:
    def __init__(self, **kwargs):
        #Default Graphics Parameters
        self.window = kwargs['windowInstance']
        self.scaler = kwargs['scaler']; self.batch = kwargs['batch']

        self.guioConfig = kwargs['guioConfig']

        self.imageManager  = kwargs['imageManager']
        self.audioManager  = kwargs['audioManager']
        self.visualManager = kwargs['visualManager']
        
        self.ipcA = kwargs['ipcA']
        
        self.baseInitParams = {'windowInstance': self.window, 'batch': self.batch, 'scaler': self.scaler, 'guioConfig': self.guioConfig, 'sysFunctions': kwargs['sysFunctions'], 'imageManager': self.imageManager, 'audioManager': self.audioManager, 'visualManager': self.visualManager,
                               'ipcA': self.ipcA}

        groupOrder = kwargs.get('groupOrder', None)
        if (groupOrder == None):
            self.group_0 = kwargs['group_0']
            self.group_1 = kwargs['group_1']
            self.group_2 = kwargs['group_2']
            self.group_3 = kwargs['group_3']
            self.groupOrder = self.group_0.order
        else:
            self.groupOrder = groupOrder
            self.group_0 = pyglet.graphics.Group(order = self.groupOrder)
            self.group_1 = pyglet.graphics.Group(order = self.groupOrder+1)
            self.group_2 = pyglet.graphics.Group(order = self.groupOrder+2)
            self.group_3 = pyglet.graphics.Group(order = self.groupOrder+3)
        
        #Object Properties
        self.name = kwargs.get('name', None)
        self.xPos  = kwargs.get('xPos', 0); self.yPos = kwargs.get('yPos', 0)
        self.width = kwargs.get('width', 0); self.height = kwargs.get('height', 0)
        self.style = kwargs.get('style', 'styleA')
        self.hitBox = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.width, self.height)
        
        #Internal Object Positioning
        self.projectionScrollBar_H = None
        self.projectionScrollBar_V = None
        useScrollBar_H = kwargs.get('useScrollBar_H', False)
        useScrollBar_V = kwargs.get('useScrollBar_V', False)
        self.scrollBarHeight = kwargs.get('scrollBarHeight', 100)
        self.style_scrollBar = kwargs.get('style_scrollBar', 'styleA')
        self.gOffset = 50

        if (self.style == None):
            if (useScrollBar_H == True):
                #Use H & V
                if (useScrollBar_V == True):
                    scrollBar_H_x      = self.xPos
                    scrollBar_H_y      = self.yPos
                    scrollBar_H_width  = self.width-self.scrollBarHeight-self.gOffset
                    scrollBar_V_x      = self.xPos+self.width-self.scrollBarHeight
                    scrollBar_V_y      = self.yPos+self.scrollBarHeight+self.gOffset
                    scrollBar_V_width  = self.height-self.scrollBarHeight-self.gOffset
                    spe_viewport_x      = (self.xPos)*self.scaler
                    spe_viewport_y      = (self.yPos+self.scrollBarHeight+self.gOffset)*self.scaler
                    spe_viewport_width  = (self.width-self.scrollBarHeight-self.gOffset)*self.scaler
                    spe_viewport_height = (self.height-self.scrollBarHeight-self.gOffset)*self.scaler
                #Use H Only
                else:
                    scrollBar_H_x      = self.xPos
                    scrollBar_H_y      = self.yPos
                    scrollBar_H_width  = self.width
                    spe_viewport_x      = (self.xPos)*self.scaler
                    spe_viewport_y      = (self.yPos+self.scrollBarHeight+self.gOffset)*self.scaler
                    spe_viewport_width  = (self.width)*self.scaler
                    spe_viewport_height = (self.height-self.scrollBarHeight-self.gOffset)*self.scaler
            else:
                #Use V Only
                if (useScrollBar_V == True):
                    scrollBar_V_x      = self.xPos+self.width-self.scrollBarHeight
                    scrollBar_V_y      = self.yPos
                    scrollBar_V_width  = self.height
                    spe_viewport_x      = (self.xPos)*self.scaler
                    spe_viewport_y      = (self.yPos)*self.scaler
                    spe_viewport_width  = (self.width-self.scrollBarHeight-self.gOffset)*self.scaler
                    spe_viewport_height = (self.height)*self.scaler
                #No ScrollBar
                else:
                    spe_viewport_x      = (self.xPos)*self.scaler
                    spe_viewport_y      = (self.yPos)*self.scaler
                    spe_viewport_width  = (self.width)*self.scaler
                    spe_viewport_height = (self.height)*self.scaler
        else:
            if (useScrollBar_H == True):
                #Use H & V
                if (useScrollBar_V == True):
                    scrollBar_H_x      = self.xPos+self.gOffset
                    scrollBar_H_y      = self.yPos+self.gOffset
                    scrollBar_H_width  = self.width-self.gOffset*3-self.scrollBarHeight
                    scrollBar_V_x      = self.xPos+self.width-self.gOffset-self.scrollBarHeight
                    scrollBar_V_y      = self.yPos+self.gOffset*2+self.scrollBarHeight
                    scrollBar_V_width  = self.height-self.gOffset*3-self.scrollBarHeight
                    spe_viewport_x      = (self.xPos+self.gOffset)*self.scaler
                    spe_viewport_y      = (self.yPos+self.gOffset*2+self.scrollBarHeight)*self.scaler
                    spe_viewport_width  = (self.width -self.gOffset*3-self.scrollBarHeight)*self.scaler
                    spe_viewport_height = (self.height-self.gOffset*3-self.scrollBarHeight)*self.scaler
                #Use H Only
                else:
                    scrollBar_H_x      = self.xPos+self.gOffset
                    scrollBar_H_y      = self.yPos+self.gOffset
                    scrollBar_H_width  = self.width-self.gOffset*2
                    spe_viewport_x      = (self.xPos+self.gOffset)*self.scaler
                    spe_viewport_y      = (self.yPos+self.gOffset*2+self.scrollBarHeight)*self.scaler
                    spe_viewport_width  = (self.width -self.gOffset*2)*self.scaler
                    spe_viewport_height = (self.height-self.gOffset*3-self.scrollBarHeight)*self.scaler
            else:
                #Use V Only
                if (useScrollBar_V == True):
                    scrollBar_V_x      = self.xPos+self.width-self.gOffset-self.scrollBarHeight
                    scrollBar_V_y      = self.yPos+self.gOffset
                    scrollBar_V_width  = self.height-self.gOffset*2
                    spe_viewport_x      = (self.xPos+self.gOffset)*self.scaler
                    spe_viewport_y      = (self.yPos+self.gOffset)*self.scaler
                    spe_viewport_width  = (self.width -self.gOffset*3-self.scrollBarHeight)*self.scaler
                    spe_viewport_height = (self.height-self.gOffset*2)*self.scaler
                #No ScrollBar
                else:
                    spe_viewport_x      = (self.xPos+self.gOffset)*self.scaler
                    spe_viewport_y      = (self.yPos+self.gOffset)*self.scaler
                    spe_viewport_width  = (self.width-self.gOffset*2)*self.scaler
                    spe_viewport_height = (self.height-self.gOffset*2)*self.scaler

            self.frameRadius = kwargs.get('frameRadius', 50)
            self.images = {'FRAME': self.imageManager.getImageByCode("subPageBox_typeA_"+self.style, self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(int(self.frameRadius*self.scaler)))}
            self.frameSprite = pyglet.sprite.Sprite(x = self.xPos*self.scaler, y = self.yPos*self.scaler, img = self.images['FRAME'][0], batch = self.batch, group = self.group_0)
        self.spe_viewport_full = (spe_viewport_x, spe_viewport_y, spe_viewport_width, spe_viewport_height)

        #The scrollbar will use groupOrder (group_1 ~~~ group_3)
        if (groupOrder == None):
            #print(self.name, self.group_0.projection_x0_effective, self.group_0.projection_x1_effective, self.group_0.projection_y0_effective, self.group_0.projection_y1_effective)
            self.layeredCamGroup = advanced_pyglet_groups.layeredCameraGroup(window = self.window, parentCameraGroup = self.group_0, viewport_x = spe_viewport_x, viewport_y = spe_viewport_y, viewport_width = spe_viewport_width, viewport_height = spe_viewport_height)
            if (useScrollBar_H == True): self.projectionScrollBar_H = scrollBar_typeA(**self.baseInitParams, name = 'psb_H', xPos=scrollBar_H_x, yPos=scrollBar_H_y, width=scrollBar_H_width, height=self.scrollBarHeight, align = 'horizontal', style=self.style_scrollBar, group_0 = self.group_1, group_1 = self.group_2, group_2 = self.group_3, viewRangeUpdateFunction = self.__onProjectionScrollBarUpdate, viewRange = (0, 100))
            if (useScrollBar_V == True): self.projectionScrollBar_V = scrollBar_typeA(**self.baseInitParams, name = 'psb_V', xPos=scrollBar_V_x, yPos=scrollBar_V_y, width=scrollBar_V_width, height=self.scrollBarHeight, align = 'vertical',   style=self.style_scrollBar, group_0 = self.group_1, group_1 = self.group_2, group_2 = self.group_3, viewRangeUpdateFunction = self.__onProjectionScrollBarUpdate, viewRange = (0, 100))
        else:
            self.layeredCamGroup = advanced_pyglet_groups.layeredCameraGroup(window = self.window, order = self.groupOrder, viewport_x = spe_viewport_x, viewport_y = spe_viewport_y, viewport_width = spe_viewport_width, viewport_height = spe_viewport_height)
            if (useScrollBar_H == True): self.projectionScrollBar_H = scrollBar_typeA(**self.baseInitParams, name = 'psb_H', xPos=scrollBar_H_x, yPos=scrollBar_H_y, width=scrollBar_H_width, height=self.scrollBarHeight, align = 'horizontal', style=self.style_scrollBar, groupOrder=self.groupOrder+1, viewRangeUpdateFunction = self.__onProjectionScrollBarUpdate, viewRange = (0, 100))
            if (useScrollBar_V == True): self.projectionScrollBar_V = scrollBar_typeA(**self.baseInitParams, name = 'psb_V', xPos=scrollBar_V_x, yPos=scrollBar_V_y, width=scrollBar_V_width, height=self.scrollBarHeight, align = 'vertical',   style=self.style_scrollBar, groupOrder=self.groupOrder+1, viewRangeUpdateFunction = self.__onProjectionScrollBarUpdate, viewRange = (0, 100))
        
        #Subpage GUIO Control
        self.GUIOs = dict()
        self.GUIOs_displayStatus = dict()
        self.hoveredGUIO  = None
        self.selectedGUIO = None
        self.projectionSpaceBoundary_x0 = None; self.projectionSpaceBoundary_x1 = None
        self.projectionSpaceBoundary_y0 = None; self.projectionSpaceBoundary_y1 = None
        self.projectionViewRange = [None, None, None, None]
        self.hoveredGUIO_object  = None
        self.selectedGUIO_object = None
        
        #Projection Scroll Buffer
        self.projectionScroll_interpretationInterval = 10e6
        self.projectionScroll_lastInterpreted = 0
        self.projectionScroll_dx = 0
        self.projectionScroll_dy = 0
        self.projectionScroll_accelerationFactor = 5

        #Object Status
        self.hidden = False

    def process(self, t_elapsed_ns):
        currentTime_ns = time.perf_counter_ns()
        if (self.projectionScroll_interpretationInterval <= currentTime_ns - self.projectionScroll_lastInterpreted):
            if (self.projectionScroll_dx != 0): self.__updateProjection(updateType = 3)
            if (self.projectionScroll_dy != 0): self.__updateProjection(updateType = 4)
            self.projectionScroll_lastInterpreted = currentTime_ns

        for guioInstance in self.GUIOs.values(): guioInstance.process(t_elapsed_ns)
             
    def handleMouseEvent(self, event):
        projectionSpaceCoordinate = self.layeredCamGroup.getProjectionSpaceCoordinate(event['x']*self.scaler, event['y']*self.scaler)
        event_projectionSpace = event.copy()
        event_projectionSpace['x'] = projectionSpaceCoordinate[0]/self.scaler
        event_projectionSpace['y'] = projectionSpaceCoordinate[1]/self.scaler

        hoveredWithinObject = None
        eventXScaled = event['x']*self.scaler; eventYScaled = event['y']*self.scaler
        if   ((self.projectionScrollBar_H != None) and (self.projectionScrollBar_H.isTouched(event['x'], event['y']) == True)): hoveredWithinObject = 'psb_H'
        elif ((self.projectionScrollBar_V != None) and (self.projectionScrollBar_V.isTouched(event['x'], event['y']) == True)): hoveredWithinObject = 'psb_V'
        elif ((self.spe_viewport_full[0] <= eventXScaled)                           and
              (eventXScaled <= self.spe_viewport_full[0]+self.spe_viewport_full[2]) and
              (self.spe_viewport_full[1] <= eventYScaled)                           and
              (eventYScaled <= self.spe_viewport_full[1]+self.spe_viewport_full[3])): hoveredWithinObject = 'lcg'

        if (event['eType'] == "MOVED"): #x, y, dx, dy
            if (hoveredWithinObject == self.hoveredGUIO_object):
                if (hoveredWithinObject == 'lcg'):
                    newHovered = self.__findGUIOAtPosition(event_projectionSpace['x'], event_projectionSpace['y'])
                    if (newHovered == self.hoveredGUIO): 
                        if (self.hoveredGUIO != None): self.GUIOs[self.hoveredGUIO].handleMouseEvent(event_projectionSpace)
                    else:
                        if (newHovered != None):       self.GUIOs[newHovered].handleMouseEvent({'eType': "HOVERENTERED", 'x': event_projectionSpace['x'], 'y': event_projectionSpace['y']})
                        if (self.hoveredGUIO != None): self.GUIOs[self.hoveredGUIO].handleMouseEvent({'eType': "HOVERESCAPED", 'x': event_projectionSpace['x'], 'y': event_projectionSpace['y']}) 
                    self.hoveredGUIO = newHovered
            else:
                if   (hoveredWithinObject == 'psb_H'):     self.projectionScrollBar_H.handleMouseEvent({'eType': "HOVERENTERED", 'x': event['x'], 'y': event['y']})
                elif (hoveredWithinObject == 'psb_V'):     self.projectionScrollBar_V.handleMouseEvent({'eType': "HOVERENTERED", 'x': event['x'], 'y': event['y']})
                elif (hoveredWithinObject == 'lcg'):
                    newHovered = self.__findGUIOAtPosition(event_projectionSpace['x'], event_projectionSpace['y'])
                    if (newHovered != None): self.GUIOs[newHovered].handleMouseEvent({'eType': "HOVERENTERED", 'x': event_projectionSpace['x'], 'y': event_projectionSpace['y']})
                    self.hoveredGUIO = newHovered
                if   (self.hoveredGUIO_object == 'psb_H'): self.projectionScrollBar_H.handleMouseEvent({'eType': "HOVERESCAPED", 'x': event['x'], 'y': event['y']})
                elif (self.hoveredGUIO_object == 'psb_V'): self.projectionScrollBar_V.handleMouseEvent({'eType': "HOVERESCAPED", 'x': event['x'], 'y': event['y']})
                elif (self.hoveredGUIO_object == 'lcg'):
                    if (self.hoveredGUIO != None): self.GUIOs[self.hoveredGUIO].handleMouseEvent({'eType': "HOVERESCAPED", 'x': event_projectionSpace['x'], 'y': event_projectionSpace['y']})
                
        elif (event['eType'] == "PRESSED"): #x, y, button, modifiers
            if   (self.hoveredGUIO_object == 'psb_H'): self.projectionScrollBar_H.handleMouseEvent(event)
            elif (self.hoveredGUIO_object == 'psb_V'): self.projectionScrollBar_V.handleMouseEvent(event)
            elif (self.hoveredGUIO_object == 'lcg'):
                if (self.hoveredGUIO != self.selectedGUIO):
                    if (self.selectedGUIO != None): self.GUIOs[self.selectedGUIO].handleMouseEvent({'eType': "SELECTIONESCAPED", 'x': event_projectionSpace['x'], 'y': event_projectionSpace['y'], 'button': event_projectionSpace['button'], 'modifiers': event_projectionSpace['modifiers']})
                    self.selectedGUIO = self.hoveredGUIO
                if (self.hoveredGUIO != None): self.GUIOs[self.hoveredGUIO].handleMouseEvent(event_projectionSpace)
            self.selectedGUIO_object = self.hoveredGUIO_object

        elif (event['eType'] == "RELEASED"): #x, y, button, modifiers
            if (self.selectedGUIO_object != None):
                if   (self.selectedGUIO_object == 'psb_H'): self.projectionScrollBar_H.handleMouseEvent(event)
                elif (self.selectedGUIO_object == 'psb_V'): self.projectionScrollBar_V.handleMouseEvent(event)
                elif (self.selectedGUIO_object == 'lcg'):
                    if (self.selectedGUIO != None): self.GUIOs[self.selectedGUIO].handleMouseEvent(event_projectionSpace)
                    if (self.hoveredGUIO != self.selectedGUIO): #If mouse was released after a 'drag', find the object at the mouse release location and send 'HOVERENTERED' and 'HOVERESCAPED' signal to the corresponding objects
                        if (self.hoveredGUIO != None):  self.GUIOs[self.hoveredGUIO].handleMouseEvent({'eType': "HOVERENTERED", 'x': event_projectionSpace['x'], 'y': event_projectionSpace['y']})
                        if (self.selectedGUIO != None): self.GUIOs[self.selectedGUIO].handleMouseEvent({'eType': "HOVERESCAPED", 'x': event_projectionSpace['x'], 'y': event_projectionSpace['y']})
                
        elif (event['eType'] == "DRAGGED"): #x, y, dx, dy, button, modifiers
            if (self.selectedGUIO_object != None):
                if   (self.selectedGUIO_object == 'psb_H'): self.projectionScrollBar_H.handleMouseEvent(event)
                elif (self.selectedGUIO_object == 'psb_V'): self.projectionScrollBar_V.handleMouseEvent(event)
                elif (self.selectedGUIO_object == 'lcg'):
                    newHovered = self.__findGUIOAtPosition(event_projectionSpace['x'], event_projectionSpace['y'])
                    if (self.selectedGUIO != None): self.GUIOs[self.selectedGUIO].handleMouseEvent(event_projectionSpace)
                    if (newHovered != self.hoveredGUIO):
                        if (newHovered != None):       self.GUIOs[newHovered].handleMouseEvent({'eType': "DHOVERENTERED", 'x': event_projectionSpace['x'], 'y': event_projectionSpace['y'], 'selectedGUIO': self.selectedGUIO})   #To newly hovered object
                        if (self.hoveredGUIO != None): self.GUIOs[self.hoveredGUIO].handleMouseEvent({'eType': "DHOVERESCAPED", 'x': event_projectionSpace['x'], 'y': event_projectionSpace['y']})                                #To previously hovered object
                        self.hoveredGUIO = newHovered
            
        elif (event['eType'] == "SCROLLED"): #x, y, scroll_x, scroll_y
            if (self.selectedGUIO == None):
                self.projectionScroll_dx += event['scroll_x']
                self.projectionScroll_dy += event['scroll_y']
            else:
                selectedGUIOType = type(self.GUIOs[self.selectedGUIO])
                if ((selectedGUIOType == selectionBox_typeA) or (selectedGUIOType == selectionBox_typeB) or (selectedGUIOType == selectionBox_typeC) or (selectedGUIOType == subPageBox_typeA) or (selectedGUIOType == chart_drawer.chartDrawer)): 
                    self.GUIOs[self.selectedGUIO].handleMouseEvent(event_projectionSpace)
                else:
                    self.projectionScroll_dx += event['scroll_x']
                    self.projectionScroll_dy += event['scroll_y']

        elif (event['eType'] == "SELECTIONESCAPED"):
            if (self.selectedGUIO != None): self.GUIOs[self.selectedGUIO].handleMouseEvent({'eType': "SELECTIONESCAPED", 'x': event_projectionSpace['x'], 'y': event_projectionSpace['y'], 'button': event_projectionSpace['button'], 'modifiers': event_projectionSpace['modifiers']})

        elif (event['eType'] == "HOVERESCAPED"):
            if (self.hoveredGUIO != None): self.GUIOs[self.hoveredGUIO].handleMouseEvent(event)
            self.hoveredGUIO = None

        self.hoveredGUIO_object = hoveredWithinObject

    def __findGUIOAtPosition(self, mouseX, mouseY):
        touchedObjects = list()
        for objectName in self.GUIOs.keys():
            if ((self.GUIOs[objectName].isTouched(mouseX, mouseY) == True) and (self.GUIOs[objectName].isHidden() == False)): touchedObjects.append(objectName)
        lastTarget = None
        for objectName in touchedObjects:
            if (lastTarget == None):                                                      lastTarget = objectName
            elif (self.GUIOs[lastTarget].groupOrder < self.GUIOs[objectName].groupOrder): lastTarget = objectName
        return lastTarget

    def handleKeyEvent(self, event):
        if (self.selectedGUIO != None): self.GUIOs[self.selectedGUIO].handleKeyEvent(event)

    def __onProjectionScrollBarUpdate(self, objectInstance):
        if   (objectInstance.name == 'psb_H'): self.__updateProjection(updateType = 1)
        elif (objectInstance.name == 'psb_V'): self.__updateProjection(updateType = 2)

    def __updateProjection(self, updateType):
        """
        [updateType == 0]: Projection Boundary Updated
        [updateType == 1]: Projection ScrollBar H Updated
        [updateType == 2]: Projection ScrollBar V Updated
        [updateType == 3]: Mouse Scrolled H
        [updateType == 4]: Mouse Scrolled V
        """
        if (updateType == 0):
            projectionBoundaryWidth_onViewportSpace  = (self.projectionSpaceBoundary_x1-self.projectionSpaceBoundary_x0)*self.scaler
            projectionBoundaryHeight_onViewportSpace = (self.projectionSpaceBoundary_y1-self.projectionSpaceBoundary_y0)*self.scaler
            #<X>
            appliedViewport_x = self.spe_viewport_full[0]
            if (projectionBoundaryWidth_onViewportSpace < self.spe_viewport_full[2]):
                appliedViewport_width = projectionBoundaryWidth_onViewportSpace
                appliedProjection_x0 = self.projectionSpaceBoundary_x0*self.scaler
                appliedProjection_x1 = self.projectionSpaceBoundary_x1*self.scaler
            else:
                appliedViewport_width = self.spe_viewport_full[2]
                if (self.projectionViewRange[0] == None):
                    appliedProjection_x0 = self.projectionSpaceBoundary_x0*self.scaler
                    appliedProjection_x1 = appliedProjection_x0 + appliedViewport_width
                else:
                    #If 'overBoundaryDelta' is positive, the previous view range exceeds the new projectionSpaceBoundary
                    overBoundaryDelta_left  = self.projectionSpaceBoundary_x0*self.scaler       - self.projectionViewRange[0]
                    overBoundaryDelta_right = self.projectionViewRange[0]+appliedViewport_width - self.projectionSpaceBoundary_x1*self.scaler
                    if (0 < overBoundaryDelta_left):
                        appliedProjection_x0 = self.projectionSpaceBoundary_x0*self.scaler
                        appliedProjection_x1 = appliedProjection_x0+appliedViewport_width
                    elif (0 < overBoundaryDelta_right):
                        appliedProjection_x1 = self.projectionSpaceBoundary_x1*self.scaler
                        appliedProjection_x0 = appliedProjection_x1-appliedViewport_width
                    else:
                        appliedProjection_x0 = self.projectionViewRange[0]
                        appliedProjection_x1 = self.projectionViewRange[0]+appliedViewport_width
            #<Y>
            if (projectionBoundaryHeight_onViewportSpace < self.spe_viewport_full[3]): 
                appliedViewport_height = projectionBoundaryHeight_onViewportSpace
                appliedViewport_y = self.spe_viewport_full[1] + self.spe_viewport_full[3] - projectionBoundaryHeight_onViewportSpace
                appliedProjection_y0 = self.projectionSpaceBoundary_y0*self.scaler
                appliedProjection_y1 = self.projectionSpaceBoundary_y1*self.scaler
            else:
                appliedViewport_height = self.spe_viewport_full[3]
                appliedViewport_y = self.spe_viewport_full[1]
                if (self.projectionViewRange[2] == None):
                    appliedProjection_y0 = self.projectionSpaceBoundary_y0*self.scaler
                    appliedProjection_y1 = appliedProjection_y0 + appliedViewport_height
                else:
                    #If 'overBoundaryDelta' is positive, the previous view range exceeds the new projectionSpaceBoundary
                    overBoundaryDelta_bottom = self.projectionSpaceBoundary_y0*self.scaler        - self.projectionViewRange[2]
                    overBoundaryDelta_top    = self.projectionViewRange[2]+appliedViewport_height - self.projectionSpaceBoundary_y1*self.scaler
                    if (0 < overBoundaryDelta_bottom):
                        appliedProjection_y0 = self.projectionSpaceBoundary_y0*self.scaler
                        appliedProjection_y1 = appliedProjection_y0+appliedViewport_height
                    elif (0 < overBoundaryDelta_top):
                        appliedProjection_y1 = self.projectionSpaceBoundary_y1*self.scaler
                        appliedProjection_y0 = appliedProjection_y1-appliedViewport_height
                    else:
                        appliedProjection_y0 = self.projectionViewRange[2]
                        appliedProjection_y1 = self.projectionViewRange[2]+appliedViewport_height

            self.projectionViewRange = [appliedProjection_x0, appliedProjection_x1, appliedProjection_y0, appliedProjection_y1]
            self.layeredCamGroup.updateViewport(viewport_x = appliedViewport_x, viewport_y = appliedViewport_y, viewport_width = appliedViewport_width, viewport_height = appliedViewport_height)
            self.layeredCamGroup.updateProjection(projection_x0 = round(appliedProjection_x0), projection_x1 = round(appliedProjection_x1), projection_y0 = round(appliedProjection_y0), projection_y1 = round(appliedProjection_y1))

            #Update ScrollBars
            if (self.projectionScrollBar_H != None): self.projectionScrollBar_H.editViewRange(((self.projectionViewRange[0]-self.projectionSpaceBoundary_x0*self.scaler)/(projectionBoundaryWidth_onViewportSpace)*100,  (self.projectionViewRange[1]-self.projectionSpaceBoundary_x0*self.scaler)/(projectionBoundaryWidth_onViewportSpace) *100))
            if (self.projectionScrollBar_V != None): self.projectionScrollBar_V.editViewRange(((self.projectionViewRange[2]-self.projectionSpaceBoundary_y0*self.scaler)/(projectionBoundaryHeight_onViewportSpace)*100, (self.projectionViewRange[3]-self.projectionSpaceBoundary_y0*self.scaler)/(projectionBoundaryHeight_onViewportSpace)*100))

        elif (updateType == 1):
            psb_viewRange = self.projectionScrollBar_H.getViewRange()
            projectionBoundaryWidth_onViewportSpace = (self.projectionSpaceBoundary_x1-self.projectionSpaceBoundary_x0)*self.scaler
            newProjectionViewRange_x0 = psb_viewRange[0]/100*projectionBoundaryWidth_onViewportSpace+self.projectionSpaceBoundary_x0*self.scaler
            newProjectionViewRange_x1 = psb_viewRange[1]/100*projectionBoundaryWidth_onViewportSpace+self.projectionSpaceBoundary_x0*self.scaler
            self.projectionViewRange[0] = newProjectionViewRange_x0
            self.projectionViewRange[1] = newProjectionViewRange_x1
            self.layeredCamGroup.updateProjection(projection_x0 = round(self.projectionViewRange[0]), projection_x1 = round(self.projectionViewRange[1]))

        elif (updateType == 2): 
            psb_viewRange = self.projectionScrollBar_V.getViewRange()
            projectionBoundaryHeight_onViewportSpace = (self.projectionSpaceBoundary_y1-self.projectionSpaceBoundary_y0)*self.scaler
            newProjectionViewRange_y0 = psb_viewRange[0]/100*projectionBoundaryHeight_onViewportSpace+self.projectionSpaceBoundary_y0*self.scaler
            newProjectionViewRange_y1 = psb_viewRange[1]/100*projectionBoundaryHeight_onViewportSpace+self.projectionSpaceBoundary_y0*self.scaler
            self.projectionViewRange[2] = newProjectionViewRange_y0
            self.projectionViewRange[3] = newProjectionViewRange_y1
            self.layeredCamGroup.updateProjection(projection_y0 = round(self.projectionViewRange[2]), projection_y1 = round(self.projectionViewRange[3]))

        elif (updateType == 3):
            if ((self.projectionViewRange[0] != None) and (self.projectionViewRange[1] != None)):
                projectionDelta = self.projectionScroll_dx*self.projectionScroll_accelerationFactor
                newProjectionViewRange_x0 = self.projectionViewRange[0] + projectionDelta
                newProjectionViewRange_x1 = self.projectionViewRange[1] + projectionDelta
                #Positive
                if (0 < self.projectionScroll_dx):         
                    projectionBoundary_x1_scaled = self.projectionSpaceBoundary_x1*self.scaler
                    overBoundaryDelta = newProjectionViewRange_x1 - projectionBoundary_x1_scaled
                    if (0 < overBoundaryDelta):
                        newProjectionViewRange_x0 -= overBoundaryDelta
                        newProjectionViewRange_x1 -= overBoundaryDelta
                #Negative
                elif (self.projectionScroll_dx < 0):
                    projectionBoundary_x0_scaled = self.projectionSpaceBoundary_x0*self.scaler
                    overBoundaryDelta = projectionBoundary_x0_scaled - newProjectionViewRange_x0
                    if (0 < overBoundaryDelta):
                        newProjectionViewRange_x0 += overBoundaryDelta
                        newProjectionViewRange_x1 += overBoundaryDelta

                self.projectionViewRange[0] = newProjectionViewRange_x0
                self.projectionViewRange[1] = newProjectionViewRange_x1
                self.layeredCamGroup.updateProjection(projection_x0 = round(self.projectionViewRange[0]), projection_x1 = round(self.projectionViewRange[1]))
                if (self.projectionScrollBar_H != None):
                    self.projectionScrollBar_H.editViewRange(((self.projectionViewRange[0]-self.projectionSpaceBoundary_x0*self.scaler)/((self.projectionSpaceBoundary_x1-self.projectionSpaceBoundary_x0)*self.scaler)*100, 
                                                              (self.projectionViewRange[1]-self.projectionSpaceBoundary_x0*self.scaler)/((self.projectionSpaceBoundary_x1-self.projectionSpaceBoundary_x0)*self.scaler)*100))
            self.projectionScroll_dx = 0 

        elif (updateType == 4):
            if ((self.projectionViewRange[2] != None) and (self.projectionViewRange[3] != None)):
                projectionDelta = self.projectionScroll_dy*self.projectionScroll_accelerationFactor
                newProjectionViewRange_y0 = self.projectionViewRange[2] + projectionDelta
                newProjectionViewRange_y1 = self.projectionViewRange[3] + projectionDelta
                #Positive
                if (0 < self.projectionScroll_dy):         
                    projectionBoundary_y1_scaled = self.projectionSpaceBoundary_y1*self.scaler
                    overBoundaryDelta = newProjectionViewRange_y1 - projectionBoundary_y1_scaled
                    if (0 < overBoundaryDelta):
                        newProjectionViewRange_y0 -= overBoundaryDelta
                        newProjectionViewRange_y1 -= overBoundaryDelta
                #Negative
                elif (self.projectionScroll_dy < 0):
                    projectionBoundary_y0_scaled = self.projectionSpaceBoundary_y0*self.scaler
                    overBoundaryDelta = projectionBoundary_y0_scaled - newProjectionViewRange_y0
                    if (0 < overBoundaryDelta):
                        newProjectionViewRange_y0 += overBoundaryDelta
                        newProjectionViewRange_y1 += overBoundaryDelta

                self.projectionViewRange[2] = newProjectionViewRange_y0
                self.projectionViewRange[3] = newProjectionViewRange_y1
                self.layeredCamGroup.updateProjection(projection_y0 = round(self.projectionViewRange[2]), projection_y1 = round(self.projectionViewRange[3]))
                if (self.projectionScrollBar_V != None):
                    self.projectionScrollBar_V.editViewRange(((self.projectionViewRange[2]-self.projectionSpaceBoundary_y0*self.scaler)/((self.projectionSpaceBoundary_y1-self.projectionSpaceBoundary_y0)*self.scaler)*100, 
                                                              (self.projectionViewRange[3]-self.projectionSpaceBoundary_y0*self.scaler)/((self.projectionSpaceBoundary_y1-self.projectionSpaceBoundary_y0)*self.scaler)*100))
            self.projectionScroll_dy = 0

    def show(self):
        if (self.style != None): self.frameSprite.visible = True
        self.layeredCamGroup.show()
        if (self.projectionScrollBar_H != None): self.projectionScrollBar_H.show()
        if (self.projectionScrollBar_V != None): self.projectionScrollBar_V.show()
        for guioName in self.GUIOs: 
            if (self.GUIOs_displayStatus[guioName] == True): self.GUIOs[guioName].show()
        self.hidden = False

    def hide(self):
        if self.style is not None: 
            self.frameSprite.visible = False
        self.layeredCamGroup.hide()
        if self.projectionScrollBar_H is not None: self.projectionScrollBar_H.hide()
        if self.projectionScrollBar_V is not None: self.projectionScrollBar_V.hide()
        dummyMouseEvent = {'eType': "HOVERESCAPED", 'x': 0, 'y': 0}
        for guio in self.GUIOs.values(): 
            guio.handleMouseEvent(dummyMouseEvent)
            guio.hide()
        self.hidden = True

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y
        if (self.style == None):
            if (self.projectionScrollBar_H != None):
                #Use H & V
                if (self.projectionScrollBar_V != None):
                    scrollBar_H_x = self.xPos
                    scrollBar_H_y = self.yPos
                    scrollBar_V_x = self.xPos+self.width-self.scrollBarHeight
                    scrollBar_V_y = self.yPos+self.scrollBarHeight+self.gOffset
                    spe_viewport_x = (self.xPos)*self.scaler
                    spe_viewport_y = (self.yPos+self.scrollBarHeight+self.gOffset)*self.scaler
                #Use H Only
                else:
                    scrollBar_H_x = self.xPos
                    scrollBar_H_y = self.yPos
                    spe_viewport_x = (self.xPos)*self.scaler
                    spe_viewport_y = (self.yPos+self.scrollBarHeight+self.gOffset)*self.scaler
            else:
                #Use V Only
                if (self.projectionScrollBar_V != None):
                    scrollBar_V_x = self.xPos+self.width-self.scrollBarHeight
                    scrollBar_V_y = self.yPos
                    spe_viewport_x = (self.xPos)*self.scaler
                    spe_viewport_y = (self.yPos)*self.scaler
                #No ScrollBar
                else:
                    spe_viewport_x = (self.xPos)*self.scaler
                    spe_viewport_y = (self.yPos)*self.scaler
        else:
            if (self.projectionScrollBar_H != None):
                #Use H & V
                if (self.projectionScrollBar_V != None):
                    scrollBar_H_x = self.xPos+self.gOffset
                    scrollBar_H_y = self.yPos+self.gOffset
                    scrollBar_V_x = self.xPos+self.width-self.gOffset-self.scrollBarHeight
                    scrollBar_V_y = self.yPos+self.gOffset*2+self.scrollBarHeight
                    spe_viewport_x = (self.xPos+self.gOffset)*self.scaler
                    spe_viewport_y = (self.yPos+self.gOffset*2+self.scrollBarHeight)*self.scaler
                #Use H Only
                else:
                    scrollBar_H_x = self.xPos+self.gOffset
                    scrollBar_H_y = self.yPos+self.gOffset
                    spe_viewport_x = (self.xPos+self.gOffset)*self.scaler
                    spe_viewport_y = (self.yPos+self.gOffset*2+self.scrollBarHeight)*self.scaler
            else:
                #Use V Only
                if (self.projectionScrollBar_V != None):
                    scrollBar_V_x = self.xPos+self.width-self.gOffset-self.scrollBarHeight
                    scrollBar_V_y = self.yPos+self.gOffset
                    spe_viewport_x = (self.xPos+self.gOffset)*self.scaler
                    spe_viewport_y = (self.yPos+self.gOffset)*self.scaler
                #No ScrollBar
                else:
                    spe_viewport_x = (self.xPos+self.gOffset)*self.scaler
                    spe_viewport_y = (self.yPos+self.gOffset)*self.scaler
        self.spe_viewport_full = (spe_viewport_x, spe_viewport_y, self.spe_viewport_full[2], self.spe_viewport_full[3])

        if (self.style != None): self.frameSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.frameSprite.z)
        if (self.projectionScrollBar_H != None): self.projectionScrollBar_H.moveTo(scrollBar_H_x, scrollBar_H_y)
        if (self.projectionScrollBar_V != None): self.projectionScrollBar_V.moveTo(scrollBar_V_x, scrollBar_V_y)
        self.hitBox.reposition(xPos = self.xPos, yPos = self.yPos)
        if (0 < len(self.GUIOs)): self.__updateProjection(0)

    def resize(self, width, height):
        self.width = width; self.height = height
        if (self.style == None):
            if (self.projectionScrollBar_H != None):
                #Use H & V
                if (self.projectionScrollBar_V != None):
                    scrollBar_H_width  = self.width-self.scrollBarHeight-self.gOffset
                    scrollBar_V_x      = self.xPos+self.width-self.scrollBarHeight
                    scrollBar_V_width  = self.height-self.scrollBarHeight-self.gOffset
                    spe_viewport_width  = (self.width-self.scrollBarHeight-self.gOffset)*self.scaler
                    spe_viewport_height = (self.height-self.scrollBarHeight-self.gOffset)*self.scaler
                #Use H Only
                else:
                    scrollBar_H_width  = self.width
                    spe_viewport_width  = (self.width)*self.scaler
                    spe_viewport_height = (self.height-self.scrollBarHeight-self.gOffset)*self.scaler
            else:
                #Use V Only
                if (self.projectionScrollBar_V != None):
                    scrollBar_V_x      = self.xPos+self.width-self.scrollBarHeight
                    scrollBar_V_width  = self.height
                    spe_viewport_width  = (self.width-self.scrollBarHeight-self.gOffset)*self.scaler
                    spe_viewport_height = (self.height)*self.scaler
                #No ScrollBar
                else:
                    spe_viewport_width  = (self.width)*self.scaler
                    spe_viewport_height = (self.height)*self.scaler
        else:
            if (self.projectionScrollBar_H != None):
                #Use H & V
                if (self.projectionScrollBar_V != None):
                    scrollBar_H_width  = self.width-self.gOffset*3-self.scrollBarHeight
                    scrollBar_V_x      = self.xPos+self.width-self.gOffset-self.scrollBarHeight
                    scrollBar_V_width  = self.height-self.gOffset*3-self.scrollBarHeight
                    spe_viewport_width  = (self.width -self.gOffset*3-self.scrollBarHeight)*self.scaler
                    spe_viewport_height = (self.height-self.gOffset*3-self.scrollBarHeight)*self.scaler
                #Use H Only
                else:
                    scrollBar_H_width  = self.width-self.gOffset*2
                    spe_viewport_width  = (self.width -self.gOffset*2)*self.scaler
                    spe_viewport_height = (self.height-self.gOffset*3-self.scrollBarHeight)*self.scaler
            else:
                #Use V Only
                if (self.projectionScrollBar_V != None):
                    scrollBar_V_x      = self.xPos+self.width-self.gOffset-self.scrollBarHeight
                    scrollBar_V_width  = self.height-self.gOffset*2
                    spe_viewport_width  = (self.width -self.gOffset*3-self.scrollBarHeight)*self.scaler
                    spe_viewport_height = (self.height-self.gOffset*2)*self.scaler
                #No ScrollBar
                else:
                    spe_viewport_width  = (self.width-self.gOffset*2)*self.scaler
                    spe_viewport_height = (self.height-self.gOffset*2)*self.scaler
            self.images['FRAME'] = self.imageManager.getImageByCode("subPageBox_typeA_"+self.style, self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(int(self.frameRadius*self.scaler)))
            self.frameSprite.image = self.images['FRAME'][0]
        self.spe_viewport_full = (self.spe_viewport_full[0], self.spe_viewport_full[1], spe_viewport_width, spe_viewport_height)

        
        if (self.projectionScrollBar_H != None): self.projectionScrollBar_H.resize(scrollBar_H_width, self.projectionScrollBar_H.height)
        if (self.projectionScrollBar_V != None):
            self.projectionScrollBar_V.moveTo(scrollBar_V_x, self.projectionScrollBar_V.yPos)
            self.projectionScrollBar_V.resize(scrollBar_V_width, self.projectionScrollBar_V.height)

        
        self.hitBox.resize(width = self.width, height = self.height)
        if (0 < len(self.GUIOs)): self.__updateProjection(0)

    def setName(self, name): 
        self.name = name

    def getName(self): 
        return self.name

    def isTouched(self, mouseX, mouseY): 
        if (self.hidden == True): return False
        return self.hitBox.isTouched(mouseX, mouseY)

    def isHidden(self): 
        return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        if (self.style != None):
            self.images['FRAME'] = self.imageManager.getImageByLoadIndex(self.images['FRAME'][1])
            self.frameSprite.image = self.images['FRAME'][0]
        if (self.projectionScrollBar_H != None): self.projectionScrollBar_H.on_GUIThemeUpdate(**kwargs)
        if (self.projectionScrollBar_V != None): self.projectionScrollBar_V.on_GUIThemeUpdate(**kwargs)
        for guioInstance in self.GUIOs.values(): guioInstance.on_GUIThemeUpdate(**kwargs)

    def on_LanguageUpdate(self, **kwargs):
        for guioInstance in self.GUIOs.values(): guioInstance.on_LanguageUpdate(**kwargs)
    
    def addGUIO(self, name, guioType, guioInitParams):
        groupInstances = self.layeredCamGroup.getGroups(guioInitParams['groupOrder'], guioInitParams['groupOrder']+guioType.getGroupRequirement()); del guioInitParams['groupOrder']
        self.GUIOs[name] = guioType(**self.baseInitParams, **guioInitParams, **groupInstances)
        if (self.hidden == True): self.GUIOs[name].hide()
        else:                     self.GUIOs[name].show()
        self.GUIOs_displayStatus[name] = True

        projectionBoundaryUpdated = False
        if ((self.projectionSpaceBoundary_x0 == None) or (guioInitParams['xPos']          < self.projectionSpaceBoundary_x0)):                 self.projectionSpaceBoundary_x0 = guioInitParams['xPos'];                          projectionBoundaryUpdated = True
        if ((self.projectionSpaceBoundary_x1 == None) or (self.projectionSpaceBoundary_x1 < guioInitParams['xPos']+guioInitParams['width'])):  self.projectionSpaceBoundary_x1 = guioInitParams['xPos']+guioInitParams['width'];  projectionBoundaryUpdated = True
        if ((self.projectionSpaceBoundary_y0 == None) or (guioInitParams['yPos']          < self.projectionSpaceBoundary_y0)):                 self.projectionSpaceBoundary_y0 = guioInitParams['yPos'];                          projectionBoundaryUpdated = True
        if ((self.projectionSpaceBoundary_y1 == None) or (self.projectionSpaceBoundary_y1 < guioInitParams['yPos']+guioInitParams['height'])): self.projectionSpaceBoundary_y1 = guioInitParams['yPos']+guioInitParams['height']; projectionBoundaryUpdated = True
        if (projectionBoundaryUpdated == True): self.__updateProjection(updateType = 0)

    def hideGUIO(self, guioName):
        self.GUIOs_displayStatus[guioName] = False
        if (self.GUIOs[guioName].isHidden() == False): self.GUIOs[guioName].hide()

    def showGUIO(self, guioName):
        self.GUIOs_displayStatus[guioName] = True
        if ((self.GUIOs[guioName].isHidden() == True) and (self.hidden == False)): self.GUIOs[guioName].show()

    def moveGUIO(self, guioName, x, y):
        if (guioName in self.GUIOs):
            self.GUIOs[guioName].moveTo(x, y)
            if (self.__updateProjectionSpaceBoundary() == True): self.__updateProjection(updateType = 0)

    def resizeGUIO(self, guioName, width, height):
        if (guioName in self.GUIOs):
            self.GUIOs[guioName].resize(width, height)
            if (self.__updateProjectionSpaceBoundary() == True): self.__updateProjection(updateType = 0)

    def moveProjectionView(self, newProjection_x0 = None, newProjection_y0 = None):
        if (newProjection_x0 != None):
            newProjectionViewRange_x0 = newProjection_x0*self.scaler
            newProjectionViewRange_x1 = newProjection_x0*self.scaler + (self.projectionViewRange[1]-self.projectionViewRange[0])
            #Positive
            if (0 < self.projectionScroll_dx):         
                projectionBoundary_x1_scaled = self.projectionSpaceBoundary_x1*self.scaler
                overBoundaryDelta = newProjectionViewRange_x1 - projectionBoundary_x1_scaled
                if (0 < overBoundaryDelta):
                    newProjectionViewRange_x0 -= overBoundaryDelta
                    newProjectionViewRange_x1 -= overBoundaryDelta
            #Negative
            elif (self.projectionScroll_dx < 0):
                projectionBoundary_x0_scaled = self.projectionSpaceBoundary_x0*self.scaler
                overBoundaryDelta = projectionBoundary_x0_scaled - newProjectionViewRange_x0
                if (0 < overBoundaryDelta):
                    newProjectionViewRange_x0 += overBoundaryDelta
                    newProjectionViewRange_x1 += overBoundaryDelta

            self.projectionViewRange[0] = newProjectionViewRange_x0
            self.projectionViewRange[1] = newProjectionViewRange_x1
            self.layeredCamGroup.updateProjection(projection_x0 = self.projectionViewRange[0], projection_x1 = self.projectionViewRange[1])
            if (self.projectionScrollBar_H != None):
                self.projectionScrollBar_H.editViewRange(((self.projectionViewRange[0]-self.projectionSpaceBoundary_x0*self.scaler)/((self.projectionSpaceBoundary_x1-self.projectionSpaceBoundary_x0)*self.scaler)*100, 
                                                            (self.projectionViewRange[1]-self.projectionSpaceBoundary_x0*self.scaler)/((self.projectionSpaceBoundary_x1-self.projectionSpaceBoundary_x0)*self.scaler)*100))

        if (newProjection_y0 != None):
            newProjectionViewRange_y0 = newProjection_y0*self.scaler
            newProjectionViewRange_y1 = newProjection_y0*self.scaler + (self.projectionViewRange[3]-self.projectionViewRange[2])
            #Positive
            if (0 < self.projectionScroll_dy):
                projectionBoundary_y1_scaled = self.projectionSpaceBoundary_y1*self.scaler
                overBoundaryDelta = newProjectionViewRange_y1 - projectionBoundary_y1_scaled
                if (0 < overBoundaryDelta):
                    newProjectionViewRange_y0 -= overBoundaryDelta
                    newProjectionViewRange_y1 -= overBoundaryDelta
            #Negative
            elif (self.projectionScroll_dy < 0):
                projectionBoundary_y0_scaled = self.projectionSpaceBoundary_y0*self.scaler
                overBoundaryDelta = projectionBoundary_y0_scaled - newProjectionViewRange_y0
                if (0 < overBoundaryDelta):
                    newProjectionViewRange_y0 += overBoundaryDelta
                    newProjectionViewRange_y1 += overBoundaryDelta

            self.projectionViewRange[2] = newProjectionViewRange_y0
            self.projectionViewRange[3] = newProjectionViewRange_y1
            self.layeredCamGroup.updateProjection(projection_y0 = self.projectionViewRange[2], projection_y1 = self.projectionViewRange[3])
            if (self.projectionScrollBar_V != None):
                self.projectionScrollBar_V.editViewRange(((self.projectionViewRange[2]-self.projectionSpaceBoundary_y0*self.scaler)/((self.projectionSpaceBoundary_y1-self.projectionSpaceBoundary_y0)*self.scaler)*100, 
                                                          (self.projectionViewRange[3]-self.projectionSpaceBoundary_y0*self.scaler)/((self.projectionSpaceBoundary_y1-self.projectionSpaceBoundary_y0)*self.scaler)*100))

    def __updateProjectionSpaceBoundary(self):
        projectionSpaceBoundary_x0 = None; projectionSpaceBoundary_x1 = None
        projectionSpaceBoundary_y0 = None; projectionSpaceBoundary_y1 = None
        for guioInstance in self.GUIOs.values():
            if ((projectionSpaceBoundary_x0 == None) or (guioInstance.xPos          < projectionSpaceBoundary_x0)):            projectionSpaceBoundary_x0 = guioInstance.xPos
            if ((projectionSpaceBoundary_x1 == None) or (projectionSpaceBoundary_x1 < guioInstance.xPos+guioInstance.width)):  projectionSpaceBoundary_x1 = guioInstance.xPos+guioInstance.width
            if ((projectionSpaceBoundary_y0 == None) or (guioInstance.yPos          < projectionSpaceBoundary_y0)):            projectionSpaceBoundary_y0 = guioInstance.yPos
            if ((projectionSpaceBoundary_y1 == None) or (projectionSpaceBoundary_y1 < guioInstance.yPos+guioInstance.height)): projectionSpaceBoundary_y1 = guioInstance.yPos+guioInstance.height
        if ((projectionSpaceBoundary_x0 != self.projectionSpaceBoundary_x0) or (projectionSpaceBoundary_x1 != self.projectionSpaceBoundary_x1) or (projectionSpaceBoundary_y0 != self.projectionSpaceBoundary_y0) or (projectionSpaceBoundary_y1 != self.projectionSpaceBoundary_y1)):
            self.projectionSpaceBoundary_x0 = projectionSpaceBoundary_x0
            self.projectionSpaceBoundary_x1 = projectionSpaceBoundary_x1
            self.projectionSpaceBoundary_y0 = projectionSpaceBoundary_y0
            self.projectionSpaceBoundary_y1 = projectionSpaceBoundary_y1
            return True
        else: return False

    def getGUIOInstance(self, name):
        if (name in self.GUIOs): return self.GUIOs[name]
        else:                    return None

    def getGroupRequirement():
        return 3
#GUIO - 'subPageBox_typeA' END --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
