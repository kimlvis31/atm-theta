from gui.go_base import hit_boxes

import pyglet

#GUIO - 'slider_typeA' ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class slider_typeA:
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
        
        self.name = kwargs.get('name', None)
        self.xPos = kwargs.get('xPos', 0); self.yPos = kwargs.get('yPos', 0)
        self.width = kwargs.get('width', 0); self.height = kwargs.get('height', 0)
        self.align = kwargs.get('align', 'horizontal');
        self.style = kwargs.get('style', 'styleA')

        #Functional Object Parameters
        self.hoverFunction       = kwargs.get('hoverFunction',       None)
        self.hoverEscapeFunction = kwargs.get('hoverEscapeFunction', None)
        self.pressFunction       = kwargs.get('pressFunction',       None)
        self.releaseFunction     = kwargs.get('releaseFunction',     None)
        self.valueUpdateFunction = kwargs.get('valueUpdateFunction', None)
        
        #-----These values are resolution scaled
        self.sliderValue = kwargs.get('sliderValue', 50)
        self.railLength = self.width - self.height/2
        self.buttonSize = self.height
        
        if (self.align == 'horizontal'): self.buttonPos_0 = self.xPos+(self.width-self.railLength-self.buttonSize)/2
        elif (self.align == 'vertical'): self.buttonPos_0 = self.yPos+(self.width-self.railLength-self.buttonSize)/2

        if (self.align == 'horizontal'):
            self.images = {'DEFAULT_SLIDER':  self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_DEFAULT", self.width*self.scaler, self.height/2*self.scaler),
                           'HOVERED_SLIDER':  self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_HOVERED", self.width*self.scaler, self.height/2*self.scaler),
                           'PRESSED_SLIDER':  self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_PRESSED", self.width*self.scaler, self.height/2*self.scaler),
                           'DEFAULT_BUTTON':  self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_DEFAULT", self.buttonSize*self.scaler, self.buttonSize*self.scaler),
                           'HOVERED_BUTTON':  self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_HOVERED", self.buttonSize*self.scaler, self.buttonSize*self.scaler),
                           'PRESSED_BUTTON':  self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_PRESSED", self.buttonSize*self.scaler, self.buttonSize*self.scaler),
                           'INACTIVEMASK_SLIDER': self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_INACTIVEMASK", self.width*self.scaler, self.height/2*self.scaler),
                           'INACTIVEMASK_BUTTON': self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_INACTIVEMASK", self.buttonSize*self.scaler, self.buttonSize*self.scaler)}
        elif (self.align == 'vertical'):
            self.images = {'DEFAULT_SLIDER':  self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_DEFAULT", self.height/2*self.scaler, self.width*self.scaler),
                           'HOVERED_SLIDER':  self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_HOVERED", self.height/2*self.scaler, self.width*self.scaler),
                           'PRESSED_SLIDER':  self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_PRESSED", self.height/2*self.scaler, self.width*self.scaler),
                           'DEFAULT_BUTTON':  self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_DEFAULT", self.buttonSize*self.scaler, self.buttonSize*self.scaler),
                           'HOVERED_BUTTON':  self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_HOVERED", self.buttonSize*self.scaler, self.buttonSize*self.scaler),
                           'PRESSED_BUTTON':  self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_PRESSED", self.buttonSize*self.scaler, self.buttonSize*self.scaler),
                           'INACTIVEMASK_SLIDER': self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_INACTIVEMASK", self.height/2*self.scaler, self.width*self.scaler),
                           'INACTIVEMASK_BUTTON': self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_INACTIVEMASK", self.buttonSize*self.scaler, self.buttonSize*self.scaler)}

        #Graphics Sprites
        if (self.align == 'horizontal'): 
            self.sliderSprite = pyglet.sprite.Sprite(x = self.xPos*self.scaler, y = (self.yPos+self.height/4)*self.scaler,                   img = self.images['DEFAULT_SLIDER'][0], batch = self.batch, group = self.group_0)
            self.buttonSprite = pyglet.sprite.Sprite(x = self.xPos*self.scaler, y = (self.yPos+(self.height-self.buttonSize)/2)*self.scaler, img = self.images['DEFAULT_BUTTON'][0], batch = self.batch, group = self.group_1)
        elif (self.align == 'vertical'): 
            self.sliderSprite = pyglet.sprite.Sprite(x = (self.xPos+self.height/4)*self.scaler,                   y = self.yPos*self.scaler, img = self.images['DEFAULT_SLIDER'][0], batch = self.batch, group = self.group_0)
            self.buttonSprite = pyglet.sprite.Sprite(x = (self.xPos+(self.height-self.buttonSize)/2)*self.scaler, y = self.yPos*self.scaler, img = self.images['DEFAULT_BUTTON'][0], batch = self.batch, group = self.group_1)
        self.inactiveMask_slider = pyglet.sprite.Sprite(x = self.sliderSprite.x,     y = self.sliderSprite.y,     img = self.images['INACTIVEMASK_SLIDER'][0], batch = self.batch, group = self.group_2); self.inactiveMask_slider.visible = False
        self.inactiveMask_button = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['INACTIVEMASK_BUTTON'][0], batch = self.batch, group = self.group_2); self.inactiveMask_button.visible = False
        #Hitbox
        if (self.align == 'horizontal'): self.hitBox_slider = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos+self.height/4, self.width, self.height/2)
        elif (self.align == 'vertical'): self.hitBox_slider = hit_boxes.hitBox_Rectangular(self.xPos+self.height/4, self.yPos, self.height/2, self.width)
        self.hitBox_button = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.buttonSize, self.buttonSize)

        #Status Variables
        self.status = "DEFAULT"; self.status_slider = "DEFAULT"; self.status_button = "DEFAULT"
        self.hidden = False; self.deactivated = False

        #Initial Positioning
        self.__positionButton(self.sliderValue)

    def process(self, t_elapsed_ns): pass

    def handleMouseEvent(self, event):
        eType = event['eType']
        active = not (self.deactivated or self.hidden)

        if eType == "HOVERENTERED":
            self.status = "HOVERED"
            if active:
                if self.hitBox_slider.isTouched(event['x'], event['y']):
                    self.audioManager.playAudioByCode('slider_typeA_HOVERED_A')
                    self.sliderSprite.image = self.images[self.status+"_SLIDER"][0]; self.status_slider = "HOVERED"
                if self.hitBox_button.isTouched(event['x'], event['y']):
                    self.audioManager.playAudioByCode('slider_typeA_HOVERED_A')
                    self.buttonSprite.image = self.images[self.status+"_BUTTON"][0]; self.status_button = "HOVERED"
                if self.hoverFunction: self.hoverFunction(self)

        elif eType == "HOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                self.sliderSprite.image = self.images[self.status+"_SLIDER"][0]; self.status_slider = "DEFAULT"
                self.buttonSprite.image = self.images[self.status+"_BUTTON"][0]; self.status_button = "DEFAULT"

        elif eType == "PRESSED":
            self.status = "PRESSED"
            if active:
                self.audioManager.playAudioByCode('slider_typeA_PRESSED_A')
                self.sliderSprite.image = self.images[self.status+"_SLIDER"][0]; self.status_slider = "PRESSED"
                self.buttonSprite.image = self.images[self.status+"_BUTTON"][0]; self.status_button = "PRESSED"
                if self.align == 'horizontal': self.__positionButton(self.__calculateSliderValue(event['x']))
                elif self.align == 'vertical': self.__positionButton(self.__calculateSliderValue(event['y']))
                if self.pressFunction: self.pressFunction(self)

        elif eType == "RELEASED":
            self.status = "HOVERED"
            if active:
                self.audioManager.playAudioByCode('slider_typeA_RELEASED_A')
                self.sliderSprite.image = self.images[self.status+"_SLIDER"][0]; self.status_slider = "HOVERED"
                self.buttonSprite.image = self.images[self.status+"_BUTTON"][0]; self.status_button = "HOVERED"
                if self.releaseFunction: self.releaseFunction(self)

        elif eType == "DRAGGED":
            if self.status == "PRESSED":
                if active:
                    if self.align == 'horizontal': self.__positionButton(self.__calculateSliderValue(event['x']))
                    elif self.align == 'vertical': self.__positionButton(self.__calculateSliderValue(event['y']))

        elif eType == "MOVED":
            if active:
                sliderTouched = self.hitBox_slider.isTouched(event['x'], event['y'])
                if   sliderTouched and self.status_slider == "DEFAULT": self.sliderSprite.image = self.images["HOVERED_SLIDER"][0]; self.status_slider = "HOVERED"; self.audioManager.playAudioByCode('slider_typeA_HOVERED_A')
                elif not sliderTouched and self.status_slider == "HOVERED": self.sliderSprite.image = self.images["DEFAULT_SLIDER"][0]; self.status_slider = "DEFAULT"
                buttonTouched = self.hitBox_button.isTouched(event['x'], event['y'])
                if   buttonTouched and self.status_button == "DEFAULT": self.buttonSprite.image = self.images["HOVERED_BUTTON"][0]; self.status_button = "HOVERED"; self.audioManager.playAudioByCode('slider_typeA_HOVERED_A')
                elif not buttonTouched and self.status_button == "HOVERED": self.buttonSprite.image = self.images["DEFAULT_BUTTON"][0]; self.status_button = "DEFAULT"

    def handleKeyEvent(self, event): pass

    def show(self):
        self.hidden = False
        self.sliderSprite.visible = True
        self.buttonSprite.visible = True
        if (self.deactivated == True):
            self.inactiveMask_slider.visible = True
            self.inactiveMask_button.x = self.buttonSprite.x; self.inactiveMask_button.y = self.buttonSprite.y;
            self.inactiveMask_button.visible = True

    def hide(self):
        self.hidden = True
        self.sliderSprite.visible = False
        self.buttonSprite.visible = False
        self.inactiveMask_slider.visible = False
        self.inactiveMask_button.visible = False

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y
        if (self.align == 'horizontal'):
            self.buttonPos_0 = self.xPos+(self.width-self.railLength-self.buttonSize)/2
            self.sliderSprite.position = (self.xPos*self.scaler, (self.yPos+self.height/4)*self.scaler, self.sliderSprite.z)
            self.buttonSprite.position = ((self.buttonPos_0+(self.sliderValue*self.railLength/100))*self.scaler, (self.yPos+(self.height-self.buttonSize)/2)*self.scaler, self.buttonSprite.z)
        elif (self.align == 'vertical'):
            self.buttonPos_0 = self.yPos+(self.width-self.railLength-self.buttonSize)/2
            self.sliderSprite.position = ((self.xPos+self.height/4)*self.scaler, self.yPos*self.scaler, self.sliderSprite.z)
            self.buttonSprite.position = ((self.xPos+(self.height-self.buttonSize)/2)*self.scaler, (self.buttonPos_0+(self.sliderValue*self.railLength/100))*self.scaler, self.buttonSprite.z)

        self.inactiveMask_slider.position = (self.sliderSprite.x, self.sliderSprite.y, self.sliderSprite.z)
        self.inactiveMask_button.position = (self.buttonSprite.x, self.buttonSprite.y, self.buttonSprite.z)
        self.hitBox_slider.reposition(xPos = self.sliderSprite.x/self.scaler, yPos = self.sliderSprite.y/self.scaler)
        self.hitBox_button.reposition(xPos = self.buttonSprite.x/self.scaler, yPos = self.buttonSprite.y/self.scaler)
            

    def resize(self, width, height):
        self.width = width; self.height = height
        self.railLength = self.width - self.height/2
        self.buttonSize = self.height
        if (self.align == 'horizontal'):
            self.images['DEFAULT_SLIDER']      = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_DEFAULT",      self.width*self.scaler,      self.height/2*self.scaler)
            self.images['HOVERED_SLIDER']      = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_HOVERED",      self.width*self.scaler,      self.height/2*self.scaler)
            self.images['PRESSED_SLIDER']      = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_PRESSED",      self.width*self.scaler,      self.height/2*self.scaler)
            self.images['DEFAULT_BUTTON']      = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_DEFAULT",      self.buttonSize*self.scaler, self.buttonSize*self.scaler)
            self.images['HOVERED_BUTTON']      = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_HOVERED",      self.buttonSize*self.scaler, self.buttonSize*self.scaler)
            self.images['PRESSED_BUTTON']      = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_PRESSED",      self.buttonSize*self.scaler, self.buttonSize*self.scaler)
            self.images['INACTIVEMASK_SLIDER'] = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_INACTIVEMASK", self.width*self.scaler,      self.height/2*self.scaler)
            self.images['INACTIVEMASK_BUTTON'] = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_INACTIVEMASK", self.buttonSize*self.scaler, self.buttonSize*self.scaler)
        elif (self.align == 'vertical'): 
            self.images['DEFAULT_SLIDER']      = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_DEFAULT",      self.height/2*self.scaler,   self.width*self.scaler)
            self.images['HOVERED_SLIDER']      = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_HOVERED",      self.height/2*self.scaler,   self.width*self.scaler)
            self.images['PRESSED_SLIDER']      = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_PRESSED",      self.height/2*self.scaler,   self.width*self.scaler)
            self.images['DEFAULT_BUTTON']      = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_DEFAULT",      self.buttonSize*self.scaler, self.buttonSize*self.scaler)
            self.images['HOVERED_BUTTON']      = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_HOVERED",      self.buttonSize*self.scaler, self.buttonSize*self.scaler)
            self.images['PRESSED_BUTTON']      = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_PRESSED",      self.buttonSize*self.scaler, self.buttonSize*self.scaler)
            self.images['INACTIVEMASK_SLIDER'] = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_S_INACTIVEMASK", self.height/2*self.scaler,   self.width*self.scaler)
            self.images['INACTIVEMASK_BUTTON'] = self.imageManager.getImageByCode("slider_typeA_"+self.style+"_B_INACTIVEMASK", self.buttonSize*self.scaler, self.buttonSize*self.scaler)
        self.sliderSprite.image = self.images[self.status+'_SLIDER'][0]
        self.buttonSprite.image = self.images[self.status+'_BUTTON'][0]
        self.inactiveMask_slider.image = self.images['INACTIVEMASK_SLIDER'][0]
        self.inactiveMask_button.image = self.images['INACTIVEMASK_BUTTON'][0]

        if (self.align == 'horizontal'): self.hitBox_slider.resize(width = self.width, height = self.height/2)
        elif (self.align == 'vertical'): self.hitBox_slider.resize(width = self.height/2, height = self.width)
        self.hitBox_button.resize(width = self.buttonSize, height = self.buttonSize)
        
        if (self.align == 'horizontal'):
            self.buttonPos_0 = self.xPos+(self.width-self.railLength-self.buttonSize)/2
            self.sliderSprite.y = (self.yPos+self.height/4)*self.scaler
            self.buttonSprite.position = ((self.buttonPos_0+(self.sliderValue*self.railLength/100))*self.scaler, (self.yPos+(self.height-self.buttonSize)/2)*self.scaler, self.buttonSprite.z)
            self.inactiveMask_slider.y = self.sliderSprite.y
            self.inactiveMask_button.position = (self.buttonSprite.x, self.buttonSprite.y, self.buttonSprite.z)
            self.hitBox_slider.reposition(xPos = self.sliderSprite.x/self.scaler)
            self.hitBox_button.reposition(xPos = self.buttonSprite.x/self.scaler, yPos = self.buttonSprite.y/self.scaler)
        elif (self.align == 'vertical'):
            self.sliderSprite.x = (self.xPos+self.height/4)*self.scaler
            self.buttonSprite.position = ((self.xPos+(self.height-self.buttonSize)/2)*self.scaler, (self.buttonPos_0+(self.sliderValue*self.railLength/100))*self.scaler, self.buttonSprite.z)
            self.inactiveMask_slider.x = self.sliderSprite.x
            self.inactiveMask_button.position = (self.buttonSprite.x, self.buttonSprite.y, self.buttonSprite.z)
            self.hitBox_slider.reposition(yPos = self.sliderSprite.y/self.scaler)
            self.hitBox_button.reposition(xPos = self.buttonSprite.x/self.scaler, yPos = self.buttonSprite.y/self.scaler)

    def activate(self):
        self.deactivated = False
        self.inactiveMask_slider.visible = False
        self.inactiveMask_button.visible = False
        self.sliderSprite.image = self.images[f'{self.status_slider}_SLIDER'][0]
        self.buttonSprite.image = self.images[f'{self.status_button}_BUTTON'][0]

    def deactivate(self):
        self.deactivated = True
        if (self.hidden == False):
            self.inactiveMask_slider.visible = True
            self.inactiveMask_button.x = self.buttonSprite.x; self.inactiveMask_button.y = self.buttonSprite.y;
            self.inactiveMask_button.visible = True
            
    def setName(self, name): 
        self.name = name
    def getName(self): 
        return self.name
    def isTouched(self, mouseX, mouseY): 
        return (self.hitBox_slider.isTouched(mouseX, mouseY) or self.hitBox_button.isTouched(mouseX, mouseY))
    def isHidden(self): 
        return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        self.images['DEFAULT_SLIDER'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT_SLIDER'][1])
        self.images['HOVERED_SLIDER'] = self.imageManager.getImageByLoadIndex(self.images['HOVERED_SLIDER'][1])
        self.images['PRESSED_SLIDER'] = self.imageManager.getImageByLoadIndex(self.images['PRESSED_SLIDER'][1])
        self.images['DEFAULT_BUTTON'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT_BUTTON'][1])
        self.images['HOVERED_BUTTON'] = self.imageManager.getImageByLoadIndex(self.images['HOVERED_BUTTON'][1])
        self.images['PRESSED_BUTTON'] = self.imageManager.getImageByLoadIndex(self.images['PRESSED_BUTTON'][1])
        self.sliderSprite.image = self.images[self.status_slider+'_SLIDER'][0]
        self.buttonSprite.image = self.images[self.status_button+'_BUTTON'][0]
    def on_LanguageUpdate(self, **kwargs): 
        pass

    def getSliderValue(self): 
        return self.sliderValue

    def setSliderValue(self, newValue, callValueUpdateFunction = True):
        if ((0 <= newValue) and (newValue <= 100)):
            self.sliderValue = newValue
            self.__positionButton(newValue)
            if ((callValueUpdateFunction == True) and (self.valueUpdateFunction != None)): self.valueUpdateFunction(self)

    def __positionButton(self, posValue):
        if (self.align == 'horizontal'):
            x = self.buttonPos_0 + (posValue*self.railLength/100)
            self.buttonSprite.x        = x * self.scaler
            self.inactiveMask_button.x = x * self.scaler
            self.hitBox_button.reposition(xPos = x)
        elif (self.align == 'vertical'):
            y = self.buttonPos_0 + (posValue*self.railLength/100)
            self.buttonSprite.y        = y * self.scaler
            self.inactiveMask_button.y = y * self.scaler
            self.hitBox_button.reposition(yPos = y)

    def __calculateSliderValue(self, coordinate):
        sliderValue = (coordinate - self.buttonPos_0 - self.buttonSize/2) / self.railLength * 100
        if   (sliderValue < 0):   sliderValue = 0
        elif (100 < sliderValue): sliderValue = 100
        if (self.sliderValue != sliderValue): valueChanged = True
        else:                                 valueChanged = False
        self.sliderValue = round(sliderValue, 10)
        if ((self.valueUpdateFunction != None) and (valueChanged == True)): self.valueUpdateFunction(self)
        return self.sliderValue
        
    def getGroupRequirement(): 
        return 2
#GUIO - 'slider_typeA' END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
