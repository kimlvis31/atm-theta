from gui.go_base import hit_boxes

import pyglet

#GUIO - 'scrollBar_typeA' -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class scrollBar_typeA:
    def __init__(self, **kwargs):
        #Default Graphics Parameters
        self.scaler = kwargs['scaler']; self.batch = kwargs['batch']
        
        groupOrder = kwargs.get('groupOrder', None)
        if (groupOrder == None):
            self.group_0 = kwargs['group_0']
            self.group_1 = kwargs['group_1']
            self.group_2 = kwargs['group_2']
            self.groupOrder = self.group_0.order
        else:
            self.groupOrder = groupOrder
            self.group_0 = pyglet.graphics.Group(order = self.groupOrder)
            self.group_1 = pyglet.graphics.Group(order = self.groupOrder+1)
            self.group_2 = pyglet.graphics.Group(order = self.groupOrder+2)

        self.imageManager  = kwargs['imageManager']
        self.audioManager  = kwargs['audioManager']
        self.visualManager = kwargs['visualManager']
        
        self.name      = kwargs.get('name', None)
        self.xPos      = kwargs.get('xPos', 0)
        self.yPos      = kwargs.get('yPos', 0)
        self.width     = kwargs.get('width', 0)
        self.height    = kwargs.get('height', 0)
        self.align     = kwargs.get('align', 'horizontal')
        self.style     = kwargs.get('style', 'styleA')
        self.text      = kwargs.get('text', None)
        self.textStyle = kwargs.get('textStyle', None)

        if   self.align == 'horizontal': self.hitBox_slider = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.width, self.height)
        elif self.align == 'vertical':   self.hitBox_slider = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.height, self.width)
        self.hitBox_button = hit_boxes.hitBox_Rectangular(0, 0, 0, 0)

        #Functional Object Parameters
        self.hoverFunction       = kwargs.get('hoverFunction',       None)
        self.hoverEscapeFunction = kwargs.get('hoverEscapeFunction', None)
        self.pressFunction       = kwargs.get('pressFunction',       None)
        self.releaseFunction     = kwargs.get('releaseFunction',     None)
        self.viewRangeUpdateFunction = kwargs.get('viewRangeUpdateFunction', None)
        
        self.viewRange = kwargs.get('viewRange', [40, 60])
        
        self.buttonEdgeWidth      = int(self.height/2);                  self.buttonEdgeWidth_scaled      = int(self.buttonEdgeWidth*self.scaler)
        self.buttonBodyFullLength = self.width - self.buttonEdgeWidth*2; self.buttonBodyFullLength_scaled = int(self.buttonBodyFullLength*self.scaler)
        self.pressedPos_relToButtonCenter = None

        if (self.align == 'horizontal'):
            self.images = {'DEFAULT_FRAME':  self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_F_DEFAULT", self.width*self.scaler, self.height*self.scaler),
                           'HOVERED_FRAME':  self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_F_HOVERED", self.width*self.scaler, self.height*self.scaler),
                           'PRESSED_FRAME':  self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_F_PRESSED", self.width*self.scaler, self.height*self.scaler),
                           'DEFAULT_BUTTON': self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_B_DEFAULT", self.width*self.scaler, self.height*self.scaler),
                           'HOVERED_BUTTON': self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_B_HOVERED", self.width*self.scaler, self.height*self.scaler),
                           'PRESSED_BUTTON': self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_B_PRESSED", self.width*self.scaler, self.height*self.scaler),
                           'INACTIVEMASK': self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler)}
            self.buttonImages = {'DEFAULT_EDGE_EL': pyglet.image.ImageDataRegion(0,                                                                    0, self.buttonEdgeWidth_scaled,      self.images['DEFAULT_BUTTON'][0].height, self.images['DEFAULT_BUTTON'][0]),
                                 'DEFAULT_EDGE_EH': pyglet.image.ImageDataRegion(self.images['DEFAULT_BUTTON'][0].width - self.buttonEdgeWidth_scaled, 0, self.buttonEdgeWidth_scaled,      self.images['DEFAULT_BUTTON'][0].height, self.images['DEFAULT_BUTTON'][0]),
                                 'DEFAULT_EDGE_B':  pyglet.image.ImageDataRegion(self.buttonEdgeWidth_scaled,                                          0, self.buttonBodyFullLength_scaled, self.images['DEFAULT_BUTTON'][0].height, self.images['DEFAULT_BUTTON'][0]),
                                 'HOVERED_EDGE_EL': pyglet.image.ImageDataRegion(0,                                                                    0, self.buttonEdgeWidth_scaled,      self.images['HOVERED_BUTTON'][0].height, self.images['HOVERED_BUTTON'][0]),
                                 'HOVERED_EDGE_EH': pyglet.image.ImageDataRegion(self.images['DEFAULT_BUTTON'][0].width - self.buttonEdgeWidth_scaled, 0, self.buttonEdgeWidth_scaled,      self.images['HOVERED_BUTTON'][0].height, self.images['HOVERED_BUTTON'][0]),
                                 'HOVERED_EDGE_B':  pyglet.image.ImageDataRegion(self.buttonEdgeWidth_scaled,                                          0, self.buttonBodyFullLength_scaled, self.images['HOVERED_BUTTON'][0].height, self.images['HOVERED_BUTTON'][0]),
                                 'PRESSED_EDGE_EL': pyglet.image.ImageDataRegion(0,                                                                    0, self.buttonEdgeWidth_scaled,      self.images['PRESSED_BUTTON'][0].height, self.images['PRESSED_BUTTON'][0]),
                                 'PRESSED_EDGE_EH': pyglet.image.ImageDataRegion(self.images['DEFAULT_BUTTON'][0].width - self.buttonEdgeWidth_scaled, 0, self.buttonEdgeWidth_scaled,      self.images['PRESSED_BUTTON'][0].height, self.images['PRESSED_BUTTON'][0]),
                                 'PRESSED_EDGE_B':  pyglet.image.ImageDataRegion(self.buttonEdgeWidth_scaled,                                          0, self.buttonBodyFullLength_scaled, self.images['PRESSED_BUTTON'][0].height, self.images['PRESSED_BUTTON'][0]),
                                 'DEFAULT_COMBINED': None, 'HOVERED_COMBINED': None, 'PRESSED_COMBINED': None}

        elif (self.align == 'vertical'):
            self.images = {'DEFAULT_FRAME':  self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_F_DEFAULT", self.height*self.scaler, self.width*self.scaler),
                           'HOVERED_FRAME':  self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_F_HOVERED", self.height*self.scaler, self.width*self.scaler),
                           'PRESSED_FRAME':  self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_F_PRESSED", self.height*self.scaler, self.width*self.scaler),
                           'DEFAULT_BUTTON': self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_B_DEFAULT", self.height*self.scaler, self.width*self.scaler),
                           'HOVERED_BUTTON': self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_B_HOVERED", self.height*self.scaler, self.width*self.scaler),
                           'PRESSED_BUTTON': self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_B_PRESSED", self.height*self.scaler, self.width*self.scaler),
                           'INACTIVEMASK': self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_INACTIVEMASK", self.height*self.scaler, self.width*self.scaler)}
            self.buttonImages = {'DEFAULT_EDGE_EL': pyglet.image.ImageDataRegion(0, 0,                                                                     self.images['DEFAULT_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['DEFAULT_BUTTON'][0]),
                                 'DEFAULT_EDGE_EH': pyglet.image.ImageDataRegion(0, self.images['DEFAULT_BUTTON'][0].height - self.buttonEdgeWidth_scaled, self.images['DEFAULT_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['DEFAULT_BUTTON'][0]),
                                 'DEFAULT_EDGE_B':  pyglet.image.ImageDataRegion(0, self.buttonEdgeWidth_scaled,                                           self.images['DEFAULT_BUTTON'][0].width, self.buttonBodyFullLength_scaled, self.images['DEFAULT_BUTTON'][0]),
                                 'HOVERED_EDGE_EL': pyglet.image.ImageDataRegion(0, 0,                                                                     self.images['HOVERED_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['HOVERED_BUTTON'][0]),
                                 'HOVERED_EDGE_EH': pyglet.image.ImageDataRegion(0, self.images['HOVERED_BUTTON'][0].height - self.buttonEdgeWidth_scaled, self.images['HOVERED_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['HOVERED_BUTTON'][0]),
                                 'HOVERED_EDGE_B':  pyglet.image.ImageDataRegion(0, self.buttonEdgeWidth_scaled,                                           self.images['HOVERED_BUTTON'][0].width, self.buttonBodyFullLength_scaled, self.images['HOVERED_BUTTON'][0]),
                                 'PRESSED_EDGE_EL': pyglet.image.ImageDataRegion(0, 0,                                                                     self.images['PRESSED_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['PRESSED_BUTTON'][0]),
                                 'PRESSED_EDGE_EH': pyglet.image.ImageDataRegion(0, self.images['PRESSED_BUTTON'][0].height - self.buttonEdgeWidth_scaled, self.images['PRESSED_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['PRESSED_BUTTON'][0]),
                                 'PRESSED_EDGE_B':  pyglet.image.ImageDataRegion(0, self.buttonEdgeWidth_scaled,                                           self.images['PRESSED_BUTTON'][0].width, self.buttonBodyFullLength_scaled, self.images['PRESSED_BUTTON'][0]),
                                 'DEFAULT_COMBINED': None, 'HOVERED_COMBINED': None, 'PRESSED_COMBINED': None}
        
        self.frameSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler,  img = self.images['DEFAULT_FRAME'][0],  batch = self.batch, group = self.group_0)
        if (self.align == 'horizontal'): self.buttonSprite = pyglet.sprite.Sprite(x = self.xPos*self.scaler, y = self.yPos*self.scaler, img = self.images['DEFAULT_BUTTON'][0], batch = self.batch, group = self.group_1)
        elif (self.align == 'vertical'): self.buttonSprite = pyglet.sprite.Sprite(x = self.xPos*self.scaler, y = self.yPos*self.scaler, img = self.images['DEFAULT_BUTTON'][0], batch = self.batch, group = self.group_1)
        self.inactiveMask = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['INACTIVEMASK'][0], batch = self.batch, group = self.group_2); self.inactiveMask.visible = False

        self.status = "DEFAULT"; self.status_frame = "DEFAULT"; self.status_button = "DEFAULT"
        self.hidden = False; self.deactivated = False

        self.__positionButton()

    def process(self, t_elapsed_ns): 
        pass

    def handleMouseEvent(self, event):
        eType = event['eType']
        active = not (self.deactivated or self.hidden)

        if eType == "HOVERENTERED":
            self.status = "HOVERED"
            if active:
                if self.hitBox_slider.isTouched(event['x'], event['y']):
                    self.audioManager.playAudioByCode('scrollBar_typeA_HOVERED_A')
                    self.frameSprite.image = self.images[self.status+"_FRAME"][0]
                    self.status_frame      = "HOVERED"
                if self.hoverFunction: self.hoverFunction(self)

        elif eType == "HOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                self.frameSprite.image  = self.images[self.status+"_FRAME"][0]
                self.buttonSprite.image = self.buttonImages[self.status+"_COMBINED"]
                self.status_frame       = "DEFAULT"
                self.status_button      = "DEFAULT"

        elif eType == "PRESSED":
            self.status = "PRESSED"
            if active:
                self.audioManager.playAudioByCode('scrollBar_typeA_PRESSED_A')
                self.frameSprite.image  = self.images[self.status+"_FRAME"][0]
                self.buttonSprite.image = self.buttonImages[self.status+"_COMBINED"]
                self.status_frame       = "PRESSED"
                self.status_button      = "PRESSED"
                previousViewRange = (self.viewRange[0], self.viewRange[1])
                self.__calculateViewRange(event['x'], event['y'])
                if previousViewRange[0] != self.viewRange[0] or previousViewRange[1] != self.viewRange[1]:
                    self.__positionButton()
                    if self.viewRangeUpdateFunction: self.viewRangeUpdateFunction(self)
                    if self.pressFunction:           self.pressFunction(self)

        elif eType == "RELEASED":
            if self.status == "PRESSED":
                if active:
                    sliderTouched = self.hitBox_slider.isTouched(event['x'], event['y'])
                    buttonTouched = self.hitBox_button.isTouched(event['x'], event['y'])
                    self.audioManager.playAudioByCode('scrollBar_typeA_RELEASED_A')
                    if sliderTouched:
                        self.status        = "HOVERED"
                        self.status_frame  = "HOVERED"
                        self.status_button = "HOVERED" if buttonTouched else "DEFAULT"
                    else:
                        self.status        = "DEFAULT"
                        self.status_frame  = "DEFAULT"
                        self.status_button = "DEFAULT"
                    self.frameSprite.image  = self.images[self.status_frame+"_FRAME"][0]
                    self.buttonSprite.image = self.buttonImages[self.status_button+"_COMBINED"]
                    if self.releaseFunction: self.releaseFunction(self)

        elif eType == "DRAGGED":
            if self.status == "PRESSED":
                if active:
                    previousViewRange = (self.viewRange[0], self.viewRange[1])
                    self.__calculateViewRange(event['x'], event['y'], dragged=True)
                    if previousViewRange[0] != self.viewRange[0] or previousViewRange[1] != self.viewRange[1]:
                        self.__positionButton()
                        if self.viewRangeUpdateFunction: self.viewRangeUpdateFunction(self)

        elif eType == "MOVED":
            if active:
                buttonTouched = self.hitBox_button.isTouched(event['x'], event['y'])
                if buttonTouched and self.status_button == "DEFAULT":     
                    self.buttonSprite.image = self.buttonImages["HOVERED_COMBINED"]
                    self.status_button      = "HOVERED"
                elif not buttonTouched and self.status_button == "HOVERED": 
                    self.buttonSprite.image = self.buttonImages["DEFAULT_COMBINED"]
                    self.status_button      = "DEFAULT"

    def handleKeyEvent(self, event): 
        pass

    def show(self):
        self.hidden = False
        self.frameSprite.visible = True
        self.buttonSprite.visible = True
        if self.deactivated: self.inactiveMask.visible = True

    def hide(self):
        self.hidden = True
        self.frameSprite.visible = False
        self.buttonSprite.visible = False
        self.inactiveMask.visible = False

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y
        self.frameSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.frameSprite.z)
        if (self.align == 'horizontal'): 
            self.buttonSprite.position = ((self.xPos+self.buttonBodyFullLength*self.viewRange[0]/100)*self.scaler, self.yPos*self.scaler, self.buttonSprite.z)
            self.hitBox_button.reposition(xPos = self.buttonSprite.x/self.scaler, yPos = self.yPos)
        elif (self.align == 'vertical'): 
            self.buttonSprite.position = (self.xPos*self.scaler, (self.yPos+self.buttonBodyFullLength*self.viewRange[0]/100)*self.scaler, self.buttonSprite.z)
            self.hitBox_button.reposition(xPos = self.xPos, yPos = self.buttonSprite.y/self.scaler)
        self.inactiveMask.position = (self.frameSprite.x, self.frameSprite.y, self.frameSprite.z)
        self.hitBox_slider.reposition(xPos = self.xPos, yPos = self.yPos)

    def resize(self, width, height):
        self.width  = width
        self.height = height
        self.buttonEdgeWidth      = int(self.height/2);                  self.buttonEdgeWidth_scaled      = int(self.buttonEdgeWidth*self.scaler)
        self.buttonBodyFullLength = self.width - self.buttonEdgeWidth*2; self.buttonBodyFullLength_scaled = int(self.buttonBodyFullLength*self.scaler)
        if self.align == 'horizontal':
            self.images['DEFAULT_FRAME']  = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_F_DEFAULT",    self.width*self.scaler, self.height*self.scaler)
            self.images['HOVERED_FRAME']  = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_F_HOVERED",    self.width*self.scaler, self.height*self.scaler)
            self.images['PRESSED_FRAME']  = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_F_PRESSED",    self.width*self.scaler, self.height*self.scaler)
            self.images['DEFAULT_BUTTON'] = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_B_DEFAULT",    self.width*self.scaler, self.height*self.scaler)
            self.images['HOVERED_BUTTON'] = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_B_HOVERED",    self.width*self.scaler, self.height*self.scaler)
            self.images['PRESSED_BUTTON'] = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_B_PRESSED",    self.width*self.scaler, self.height*self.scaler)
            self.images['INACTIVEMASK']   = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler)
            self.buttonImages['DEFAULT_EDGE_EL']  = pyglet.image.ImageDataRegion(0,                                                                    0, self.buttonEdgeWidth_scaled,      self.images['DEFAULT_BUTTON'][0].height, self.images['DEFAULT_BUTTON'][0])
            self.buttonImages['DEFAULT_EDGE_EH']  = pyglet.image.ImageDataRegion(self.images['DEFAULT_BUTTON'][0].width - self.buttonEdgeWidth_scaled, 0, self.buttonEdgeWidth_scaled,      self.images['DEFAULT_BUTTON'][0].height, self.images['DEFAULT_BUTTON'][0])
            self.buttonImages['DEFAULT_EDGE_B']   = pyglet.image.ImageDataRegion(self.buttonEdgeWidth_scaled,                                          0, self.buttonBodyFullLength_scaled, self.images['DEFAULT_BUTTON'][0].height, self.images['DEFAULT_BUTTON'][0])
            self.buttonImages['HOVERED_EDGE_EL']  = pyglet.image.ImageDataRegion(0,                                                                    0, self.buttonEdgeWidth_scaled,      self.images['HOVERED_BUTTON'][0].height, self.images['HOVERED_BUTTON'][0])
            self.buttonImages['HOVERED_EDGE_EH']  = pyglet.image.ImageDataRegion(self.images['DEFAULT_BUTTON'][0].width - self.buttonEdgeWidth_scaled, 0, self.buttonEdgeWidth_scaled,      self.images['HOVERED_BUTTON'][0].height, self.images['HOVERED_BUTTON'][0])
            self.buttonImages['HOVERED_EDGE_B']   = pyglet.image.ImageDataRegion(self.buttonEdgeWidth_scaled,                                          0, self.buttonBodyFullLength_scaled, self.images['HOVERED_BUTTON'][0].height, self.images['HOVERED_BUTTON'][0])
            self.buttonImages['PRESSED_EDGE_EL']  = pyglet.image.ImageDataRegion(0,                                                                    0, self.buttonEdgeWidth_scaled,      self.images['PRESSED_BUTTON'][0].height, self.images['PRESSED_BUTTON'][0])
            self.buttonImages['PRESSED_EDGE_EH']  = pyglet.image.ImageDataRegion(self.images['DEFAULT_BUTTON'][0].width - self.buttonEdgeWidth_scaled, 0, self.buttonEdgeWidth_scaled,      self.images['PRESSED_BUTTON'][0].height, self.images['PRESSED_BUTTON'][0])
            self.buttonImages['PRESSED_EDGE_B']   = pyglet.image.ImageDataRegion(self.buttonEdgeWidth_scaled,                                          0, self.buttonBodyFullLength_scaled, self.images['PRESSED_BUTTON'][0].height, self.images['PRESSED_BUTTON'][0])
            self.buttonImages['DEFAULT_COMBINED'] = None; self.buttonImages['HOVERED_COMBINED'] = None; self.buttonImages['PRESSED_COMBINED'] = None
        elif self.align == 'vertical':
            self.images['DEFAULT_FRAME']  = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_F_DEFAULT",    self.height*self.scaler, self.width*self.scaler)
            self.images['HOVERED_FRAME']  = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_F_HOVERED",    self.height*self.scaler, self.width*self.scaler)
            self.images['PRESSED_FRAME']  = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_F_PRESSED",    self.height*self.scaler, self.width*self.scaler)
            self.images['DEFAULT_BUTTON'] = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_B_DEFAULT",    self.height*self.scaler, self.width*self.scaler)
            self.images['HOVERED_BUTTON'] = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_B_HOVERED",    self.height*self.scaler, self.width*self.scaler)
            self.images['PRESSED_BUTTON'] = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_B_PRESSED",    self.height*self.scaler, self.width*self.scaler)
            self.images['INACTIVEMASK']   = self.imageManager.getImageByCode("scrollBar_typeA_"+self.style+"_INACTIVEMASK", self.height*self.scaler, self.width*self.scaler)
            self.buttonImages['DEFAULT_EDGE_EL']  = pyglet.image.ImageDataRegion(0, 0,                                                                     self.images['DEFAULT_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['DEFAULT_BUTTON'][0])
            self.buttonImages['DEFAULT_EDGE_EH']  = pyglet.image.ImageDataRegion(0, self.images['DEFAULT_BUTTON'][0].height - self.buttonEdgeWidth_scaled, self.images['DEFAULT_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['DEFAULT_BUTTON'][0])
            self.buttonImages['DEFAULT_EDGE_B']   = pyglet.image.ImageDataRegion(0, self.buttonEdgeWidth_scaled,                                           self.images['DEFAULT_BUTTON'][0].width, self.buttonBodyFullLength_scaled, self.images['DEFAULT_BUTTON'][0])
            self.buttonImages['HOVERED_EDGE_EL']  = pyglet.image.ImageDataRegion(0, 0,                                                                     self.images['HOVERED_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['HOVERED_BUTTON'][0])
            self.buttonImages['HOVERED_EDGE_EH']  = pyglet.image.ImageDataRegion(0, self.images['HOVERED_BUTTON'][0].height - self.buttonEdgeWidth_scaled, self.images['HOVERED_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['HOVERED_BUTTON'][0])
            self.buttonImages['HOVERED_EDGE_B']   = pyglet.image.ImageDataRegion(0, self.buttonEdgeWidth_scaled,                                           self.images['HOVERED_BUTTON'][0].width, self.buttonBodyFullLength_scaled, self.images['HOVERED_BUTTON'][0])
            self.buttonImages['PRESSED_EDGE_EL']  = pyglet.image.ImageDataRegion(0, 0,                                                                     self.images['PRESSED_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['PRESSED_BUTTON'][0])
            self.buttonImages['PRESSED_EDGE_EH']  = pyglet.image.ImageDataRegion(0, self.images['PRESSED_BUTTON'][0].height - self.buttonEdgeWidth_scaled, self.images['PRESSED_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['PRESSED_BUTTON'][0])
            self.buttonImages['PRESSED_EDGE_B']   = pyglet.image.ImageDataRegion(0, self.buttonEdgeWidth_scaled,                                           self.images['PRESSED_BUTTON'][0].width, self.buttonBodyFullLength_scaled, self.images['PRESSED_BUTTON'][0])
            self.buttonImages['DEFAULT_COMBINED'] = None; self.buttonImages['HOVERED_COMBINED'] = None; self.buttonImages['PRESSED_COMBINED'] = None
        self.frameSprite.image  = self.images[self.status+'_FRAME'][0]
        self.inactiveMask.image = self.images['INACTIVEMASK'][0]
        if   self.align == 'horizontal': self.hitBox_slider.resize(width = self.width,  height = self.height)
        elif self.align == 'vertical':   self.hitBox_slider.resize(width = self.height, height = self.width)
        self.__positionButton()

    def activate(self):
        self.deactivated = False
        self.inactiveMask.visible = False
        self.frameSprite.image  = self.images[f'{self.status_frame}_FRAME'][0]
        self.buttonSprite.image = self.buttonImages[f'{self.status_button}_COMBINED']

    def deactivate(self):
        self.deactivated = True
        if not self.hidden: self.inactiveMask.visible = True

    def getViewRange(self, asInverse = False): 
        vr0, vr1 = self.viewRange
        if asInverse:
            vr0, vr1 = max(0, 100-vr1), 100-vr0
        return (vr0, vr1)

    def editViewRange(self, viewRange, asInverse=False):
        vr0, vr1 = viewRange
        if not (0 <= vr0 <= vr1 <= 100):
            return

        if asInverse:
            vr0, vr1 = max(0, 100-vr1), 100-vr0

        if (vr0, vr1) != tuple(self.viewRange):
            self.viewRange = [vr0, vr1]
            self.__positionButton()
                
    def setName(self, name): 
        self.name = name

    def getName(self): 
        return self.name
    
    def isTouched(self, mouseX, mouseY): 
        return (self.hitBox_slider.isTouched(mouseX, mouseY) or self.hitBox_button.isTouched(mouseX, mouseY))
    
    def isHidden(self): 
        return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        self.images['DEFAULT_FRAME']  = self.imageManager.getImageByLoadIndex(self.images['DEFAULT_FRAME'][1])
        self.images['HOVERED_FRAME']  = self.imageManager.getImageByLoadIndex(self.images['HOVERED_FRAME'][1])
        self.images['PRESSED_FRAME']  = self.imageManager.getImageByLoadIndex(self.images['PRESSED_FRAME'][1])
        self.images['DEFAULT_BUTTON'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT_BUTTON'][1])
        self.images['HOVERED_BUTTON'] = self.imageManager.getImageByLoadIndex(self.images['HOVERED_BUTTON'][1])
        self.images['PRESSED_BUTTON'] = self.imageManager.getImageByLoadIndex(self.images['PRESSED_BUTTON'][1])
        self.frameSprite.image  = self.images[self.status_frame+'_FRAME'][0]
        self.buttonSprite.image = self.images[self.status_button+'_BUTTON'][0]
        if self.align == 'horizontal':
            self.buttonImages = {'DEFAULT_EDGE_EL': pyglet.image.ImageDataRegion(0,                                                                    0, self.buttonEdgeWidth_scaled,      self.images['DEFAULT_BUTTON'][0].height, self.images['DEFAULT_BUTTON'][0]),
                                 'DEFAULT_EDGE_EH': pyglet.image.ImageDataRegion(self.images['DEFAULT_BUTTON'][0].width - self.buttonEdgeWidth_scaled, 0, self.buttonEdgeWidth_scaled,      self.images['DEFAULT_BUTTON'][0].height, self.images['DEFAULT_BUTTON'][0]),
                                 'DEFAULT_EDGE_B':  pyglet.image.ImageDataRegion(self.buttonEdgeWidth_scaled,                                          0, self.buttonBodyFullLength_scaled, self.images['DEFAULT_BUTTON'][0].height, self.images['DEFAULT_BUTTON'][0]),
                                 'HOVERED_EDGE_EL': pyglet.image.ImageDataRegion(0,                                                                    0, self.buttonEdgeWidth_scaled,      self.images['HOVERED_BUTTON'][0].height, self.images['HOVERED_BUTTON'][0]),
                                 'HOVERED_EDGE_EH': pyglet.image.ImageDataRegion(self.images['DEFAULT_BUTTON'][0].width - self.buttonEdgeWidth_scaled, 0, self.buttonEdgeWidth_scaled,      self.images['HOVERED_BUTTON'][0].height, self.images['HOVERED_BUTTON'][0]),
                                 'HOVERED_EDGE_B':  pyglet.image.ImageDataRegion(self.buttonEdgeWidth_scaled,                                          0, self.buttonBodyFullLength_scaled, self.images['HOVERED_BUTTON'][0].height, self.images['HOVERED_BUTTON'][0]),
                                 'PRESSED_EDGE_EL': pyglet.image.ImageDataRegion(0,                                                                    0, self.buttonEdgeWidth_scaled,      self.images['PRESSED_BUTTON'][0].height, self.images['PRESSED_BUTTON'][0]),
                                 'PRESSED_EDGE_EH': pyglet.image.ImageDataRegion(self.images['DEFAULT_BUTTON'][0].width - self.buttonEdgeWidth_scaled, 0, self.buttonEdgeWidth_scaled,      self.images['PRESSED_BUTTON'][0].height, self.images['PRESSED_BUTTON'][0]),
                                 'PRESSED_EDGE_B':  pyglet.image.ImageDataRegion(self.buttonEdgeWidth_scaled,                                          0, self.buttonBodyFullLength_scaled, self.images['PRESSED_BUTTON'][0].height, self.images['PRESSED_BUTTON'][0]),
                                 'DEFAULT_COMBINED': None, 'HOVERED_COMBINED': None, 'PRESSED_COMBINED': None}
        elif self.align == 'vertical':
            self.buttonImages = {'DEFAULT_EDGE_EL': pyglet.image.ImageDataRegion(0, 0,                                                                     self.images['DEFAULT_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['DEFAULT_BUTTON'][0]),
                                 'DEFAULT_EDGE_EH': pyglet.image.ImageDataRegion(0, self.images['DEFAULT_BUTTON'][0].height - self.buttonEdgeWidth_scaled, self.images['DEFAULT_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['DEFAULT_BUTTON'][0]),
                                 'DEFAULT_EDGE_B':  pyglet.image.ImageDataRegion(0, self.buttonEdgeWidth_scaled,                                           self.images['DEFAULT_BUTTON'][0].width, self.buttonBodyFullLength_scaled, self.images['DEFAULT_BUTTON'][0]),
                                 'HOVERED_EDGE_EL': pyglet.image.ImageDataRegion(0, 0,                                                                     self.images['HOVERED_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['HOVERED_BUTTON'][0]),
                                 'HOVERED_EDGE_EH': pyglet.image.ImageDataRegion(0, self.images['HOVERED_BUTTON'][0].height - self.buttonEdgeWidth_scaled, self.images['HOVERED_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['HOVERED_BUTTON'][0]),
                                 'HOVERED_EDGE_B':  pyglet.image.ImageDataRegion(0, self.buttonEdgeWidth_scaled,                                           self.images['HOVERED_BUTTON'][0].width, self.buttonBodyFullLength_scaled, self.images['HOVERED_BUTTON'][0]),
                                 'PRESSED_EDGE_EL': pyglet.image.ImageDataRegion(0, 0,                                                                     self.images['PRESSED_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['PRESSED_BUTTON'][0]),
                                 'PRESSED_EDGE_EH': pyglet.image.ImageDataRegion(0, self.images['PRESSED_BUTTON'][0].height - self.buttonEdgeWidth_scaled, self.images['PRESSED_BUTTON'][0].width, self.buttonEdgeWidth_scaled,      self.images['PRESSED_BUTTON'][0]),
                                 'PRESSED_EDGE_B':  pyglet.image.ImageDataRegion(0, self.buttonEdgeWidth_scaled,                                           self.images['PRESSED_BUTTON'][0].width, self.buttonBodyFullLength_scaled, self.images['PRESSED_BUTTON'][0]),
                                 'DEFAULT_COMBINED': None, 'HOVERED_COMBINED': None, 'PRESSED_COMBINED': None}
        self.__positionButton()

    def on_LanguageUpdate(self, **kwargs): 
        pass

    def __positionButton(self):
        if self.align == 'horizontal':
            bodyWidth        = round(self.buttonBodyFullLength        * (self.viewRange[1] - self.viewRange[0]) / 100)
            bodyWidth_scaled = round(self.buttonBodyFullLength_scaled * (self.viewRange[1] - self.viewRange[0]) / 100)
            self.currentButtonBodyWidth = bodyWidth
            for mode in ('DEFAULT', 'HOVERED', 'PRESSED'):
                self.buttonImages[mode+'_COMBINED'] = pyglet.image.Texture.create(bodyWidth_scaled+self.buttonEdgeWidth_scaled*2, self.images[mode+'_BUTTON'][0].height)
                self.buttonImages[mode+'_EDGE_B'] = pyglet.image.ImageDataRegion(self.buttonEdgeWidth_scaled, 0, bodyWidth_scaled, self.images[mode+'_BUTTON'][0].height, self.images[mode+'_BUTTON'][0])
                self.buttonImages[mode+'_COMBINED'].blit_into(source = self.buttonImages[mode+'_EDGE_EL'], x = 0,                                              y = 0, z = 0)
                self.buttonImages[mode+'_COMBINED'].blit_into(source = self.buttonImages[mode+'_EDGE_B'],  x = self.buttonEdgeWidth_scaled,                    y = 0, z = 0)
                self.buttonImages[mode+'_COMBINED'].blit_into(source = self.buttonImages[mode+'_EDGE_EH'], x = self.buttonEdgeWidth_scaled + bodyWidth_scaled, y = 0, z = 0)
            self.buttonSprite.image = self.buttonImages[self.status+'_COMBINED']
            xPosition = self.xPos+self.buttonBodyFullLength*self.viewRange[0]/100
            self.buttonSprite.x = xPosition*self.scaler
            self.hitBox_button.reposition(xPos = xPosition, yPos = self.yPos)
            self.hitBox_button.resize(width = bodyWidth+self.buttonEdgeWidth*2, height = self.height)

        elif self.align == 'vertical':
            bodyWidth        = round(self.buttonBodyFullLength        * (self.viewRange[1] - self.viewRange[0]) / 100)
            bodyWidth_scaled = round(self.buttonBodyFullLength_scaled * (self.viewRange[1] - self.viewRange[0]) / 100)
            self.currentButtonBodyWidth = bodyWidth
            for mode in ('DEFAULT', 'HOVERED', 'PRESSED'):
                self.buttonImages[mode+'_COMBINED'] = pyglet.image.Texture.create(self.images[mode+'_BUTTON'][0].width, bodyWidth_scaled+self.buttonEdgeWidth_scaled*2)
                self.buttonImages[mode+'_EDGE_B'] = pyglet.image.ImageDataRegion(0, self.buttonEdgeWidth_scaled, self.images[mode+'_BUTTON'][0].width, bodyWidth_scaled, self.images[mode+'_BUTTON'][0])
                self.buttonImages[mode+'_COMBINED'].blit_into(source = self.buttonImages[mode+'_EDGE_EL'], x = 0, y = 0,                                              z = 0)
                self.buttonImages[mode+'_COMBINED'].blit_into(source = self.buttonImages[mode+'_EDGE_B'],  x = 0, y = self.buttonEdgeWidth_scaled,                    z = 0)
                self.buttonImages[mode+'_COMBINED'].blit_into(source = self.buttonImages[mode+'_EDGE_EH'], x = 0, y = self.buttonEdgeWidth_scaled + bodyWidth_scaled, z = 0)
            self.buttonSprite.image = self.buttonImages[self.status+'_COMBINED']
            yPosition = self.yPos+self.buttonBodyFullLength*(self.viewRange[0])/100
            self.buttonSprite.y = yPosition*self.scaler
            self.hitBox_button.reposition(xPos = self.xPos, yPos = yPosition)
            self.hitBox_button.resize(width = self.height, height = bodyWidth+self.buttonEdgeWidth*2)

    def __calculateViewRange(self, mouseX, mouseY, dragged = False):
        #[1]: New View Range
        #---[1-1]: Drag Type
        if dragged:
            if self.align == 'horizontal':
                viewRange0 = ((mouseX-self.currentButtonBodyWidth/2-self.buttonEdgeWidth-self.pressedPos_relToButtonCenter) - (self.xPos))                        / (self.buttonBodyFullLength) * 100
                viewRange1 = ((mouseX+self.currentButtonBodyWidth/2+self.buttonEdgeWidth-self.pressedPos_relToButtonCenter) - (self.xPos+self.buttonEdgeWidth*2)) / (self.buttonBodyFullLength) * 100
            elif self.align == 'vertical':
                viewRange0 = ((mouseY-self.currentButtonBodyWidth/2-self.buttonEdgeWidth-self.pressedPos_relToButtonCenter) - (self.yPos))                        / (self.buttonBodyFullLength) * 100
                viewRange1 = ((mouseY+self.currentButtonBodyWidth/2+self.buttonEdgeWidth-self.pressedPos_relToButtonCenter) - (self.yPos+self.buttonEdgeWidth*2)) / (self.buttonBodyFullLength) * 100

        #---[1-2]: Jump Type
        else:
            if self.align == 'horizontal':
                if self.hitBox_button.isTouched(mouseX, mouseY):
                    viewRange0, viewRange1 = self.viewRange[0], self.viewRange[1]
                    self.pressedPos_relToButtonCenter = mouseX - (self.buttonSprite.x/self.scaler + self.currentButtonBodyWidth/2 + self.buttonEdgeWidth)
                else:
                    viewRange0 = ((mouseX-self.currentButtonBodyWidth/2-self.buttonEdgeWidth) - (self.xPos))                        / (self.buttonBodyFullLength) * 100
                    viewRange1 = ((mouseX+self.currentButtonBodyWidth/2+self.buttonEdgeWidth) - (self.xPos+self.buttonEdgeWidth*2)) / (self.buttonBodyFullLength) * 100
                    self.pressedPos_relToButtonCenter = 0
            elif self.align == 'vertical':
                if self.hitBox_button.isTouched(mouseX, mouseY):
                    viewRange0, viewRange1 = self.viewRange[0], self.viewRange[1]
                    self.pressedPos_relToButtonCenter = mouseY - (self.buttonSprite.y/self.scaler + self.currentButtonBodyWidth/2 + self.buttonEdgeWidth)
                else:
                    viewRange0 = ((mouseY-self.currentButtonBodyWidth/2-self.buttonEdgeWidth) - (self.yPos))                        / (self.buttonBodyFullLength) * 100
                    viewRange1 = ((mouseY+self.currentButtonBodyWidth/2+self.buttonEdgeWidth) - (self.yPos+self.buttonEdgeWidth*2)) / (self.buttonBodyFullLength) * 100
                    self.pressedPos_relToButtonCenter = 0
            
        #[2]: View Range Clipping
        if viewRange0 < 0:   
            viewRange1 += 0-viewRange0  
            viewRange0 = 0
        if 100 < viewRange1: 
            viewRange0 -= viewRange1-100
            viewRange1 = 100

        #[3]: View Range Update
        self.viewRange = [viewRange0, viewRange1]
        
    def getGroupRequirement(): 
        return 2
#GUIO - 'scrollBar_typeA' END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
