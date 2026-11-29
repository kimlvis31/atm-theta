from gui.go_base import hit_boxes

import pyglet

#GUIO - 'switch_typeB' ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class switch_typeB:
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
        if (self.width < self.height * 2): self.width = int(self.height * 2)
        self.align = kwargs.get('align', 'horizontal')
        self.style = kwargs.get('style', 'styleA')
        if (self.align == 'horizontal'): self.hitBox = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.width, self.height)
        elif (self.align == 'vertical'): self.hitBox = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.height, self.width)

        #Functional Object Parameters
        self.hoverFunction        = kwargs.get('hoverFunction',       None)
        self.hoverEscapeFunction  = kwargs.get('hoverEscapeFunction', None)
        self.pressFunction        = kwargs.get('pressFunction',       None)
        self.releaseFunction      = kwargs.get('releaseFunction',     None)
        self.statusUpdateFunction = kwargs.get('statusUpdateFunction', None)
        
        self.switchStatus = kwargs.get('switchStatus', False)

        self.buttonSizeFactor = 0.7
        if (self.align == 'horizontal'):
            self.images = {'DEFAULT_FRAME_ON':  self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_DEFAULT@ON", self.width*self.scaler, self.height*self.scaler),
                           'HOVERED_FRAME_ON':  self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_HOVERED@ON", self.width*self.scaler, self.height*self.scaler),
                           'PRESSED_FRAME_ON':  self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_PRESSED@ON", self.width*self.scaler, self.height*self.scaler),
                           'DEFAULT_FRAME_OFF': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_DEFAULT@OFF", self.width*self.scaler, self.height*self.scaler),
                           'HOVERED_FRAME_OFF': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_HOVERED@OFF", self.width*self.scaler, self.height*self.scaler),
                           'PRESSED_FRAME_OFF': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_PRESSED@OFF", self.width*self.scaler, self.height*self.scaler),
                           'DEFAULT_BUTTON': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_B_DEFAULT", self.height*self.scaler*self.buttonSizeFactor, self.height*self.scaler*self.buttonSizeFactor),
                           'HOVERED_BUTTON': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_B_HOVERED", self.height*self.scaler*self.buttonSizeFactor, self.height*self.scaler*self.buttonSizeFactor),
                           'PRESSED_BUTTON': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_B_PRESSED", self.height*self.scaler*self.buttonSizeFactor, self.height*self.scaler*self.buttonSizeFactor),
                           'INACTIVEMASK': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler)}
        elif (self.align == 'vertical'):
            self.images = {'DEFAULT_FRAME_ON':  self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_DEFAULT@ON", self.height*self.scaler, self.width*self.scaler),
                           'HOVERED_FRAME_ON':  self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_HOVERED@ON", self.height*self.scaler, self.width*self.scaler),
                           'PRESSED_FRAME_ON':  self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_PRESSED@ON", self.height*self.scaler, self.width*self.scaler),
                           'DEFAULT_FRAME_OFF': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_DEFAULT@OFF", self.height*self.scaler, self.width*self.scaler),
                           'HOVERED_FRAME_OFF': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_HOVERED@OFF", self.height*self.scaler, self.width*self.scaler),
                           'PRESSED_FRAME_OFF': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_PRESSED@OFF", self.height*self.scaler, self.width*self.scaler),
                           'DEFAULT_BUTTON': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_B_DEFAULT", self.height*self.scaler*self.buttonSizeFactor, self.height*self.scaler*self.buttonSizeFactor),
                           'HOVERED_BUTTON': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_B_HOVERED", self.height*self.scaler*self.buttonSizeFactor, self.height*self.scaler*self.buttonSizeFactor),
                           'PRESSED_BUTTON': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_B_PRESSED", self.height*self.scaler*self.buttonSizeFactor, self.height*self.scaler*self.buttonSizeFactor),
                           'INACTIVEMASK': self.imageManager.getImageByCode("switch_typeB_"+self.style+"_INACTIVEMASK", self.height*self.scaler, self.width*self.scaler)}
        if (self.switchStatus == True): self.frameSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT_FRAME_ON'][0],  batch = self.batch, group = self.group_0)
        else:                           self.frameSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT_FRAME_OFF'][0], batch = self.batch, group = self.group_0)
        if   (self.align == 'horizontal'): self.buttonSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = (self.yPos + self.height * (1-self.buttonSizeFactor)/2) * self.scaler, img = self.images['DEFAULT_BUTTON'][0], batch = self.batch, group = self.group_1)
        elif (self.align == 'vertical'):   self.buttonSprite = pyglet.sprite.Sprite(x = (self.xPos + self.height * (1-self.buttonSizeFactor)/2) * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT_BUTTON'][0], batch = self.batch, group = self.group_1)
        self.inactiveMask = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['INACTIVEMASK'][0], batch = self.batch, group = self.group_2); self.inactiveMask.visible = False
        
        self.status = "DEFAULT"
        self.hidden = False; self.deactivated = False
        self.setStatus(self.switchStatus, animate = False, callStatusUpdateFunction = False)

        #Object Animation Variables
        self.animating = False; self.animationTimer = 0; self.animationSpeed = kwargs.get('animationSpeed', 0.1)

    def process(self, t_elapsed_ns):
        if (self.animating == True):
            self.animationTimer += t_elapsed_ns / 1e9
            completion = self.animationTimer / self.animationSpeed
            if (1 <= completion): self.animating = False; completion = 1
            if (self.align == 'horizontal'):
                if (self.switchStatus == True): self.buttonSprite.x = (self.xPos+             self.height*(1-self.buttonSizeFactor)/2+(self.width-self.height)*completion) * self.scaler   #Moving from False -> True
                else:                           self.buttonSprite.x = (self.xPos+self.width - self.height*(1+self.buttonSizeFactor)/2-(self.width-self.height)*completion) * self.scaler   #Moving from True  -> False
            elif (self.align == 'vertical'):
                if (self.switchStatus == True): self.buttonSprite.y = (self.yPos+             self.height*(1-self.buttonSizeFactor)/2+(self.width-self.height)*completion) * self.scaler   #Moving from False -> True
                else:                           self.buttonSprite.y = (self.yPos+self.width - self.height*(1+self.buttonSizeFactor)/2-(self.width-self.height)*completion) * self.scaler   #Moving from True  -> False
            self.buttonSprite.image = self.images[self.status+'_BUTTON'][0]

    def handleMouseEvent(self, event):
        eType = event['eType']
        active = not (self.deactivated or self.hidden)

        if eType == "HOVERENTERED":
            self.status = "HOVERED"
            if active:
                self.audioManager.playAudioByCode('switch_typeB_HOVERED_A')
                if self.switchStatus: self.frameSprite.image = self.images['HOVERED_FRAME_ON'][0]
                else:                 self.frameSprite.image = self.images['HOVERED_FRAME_OFF'][0]
                self.buttonSprite.image = self.images['HOVERED_BUTTON'][0]
                if self.hoverFunction: self.hoverFunction(self)

        elif eType == "HOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                if self.switchStatus: self.frameSprite.image = self.images['DEFAULT_FRAME_ON'][0]
                else:                 self.frameSprite.image = self.images['DEFAULT_FRAME_OFF'][0]
                self.buttonSprite.image = self.images['DEFAULT_BUTTON'][0]

        elif eType == "DHOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                if self.switchStatus: self.frameSprite.image = self.images['DEFAULT_FRAME_ON'][0]
                else:                 self.frameSprite.image = self.images['DEFAULT_FRAME_OFF'][0]
                self.buttonSprite.image = self.images['DEFAULT_BUTTON'][0]

        elif eType == "PRESSED":
            self.status = "PRESSED"
            if active:
                self.audioManager.playAudioByCode('switch_typeB_PRESSED_A')
                if self.switchStatus: self.frameSprite.image = self.images['PRESSED_FRAME_ON'][0]
                else:                 self.frameSprite.image = self.images['PRESSED_FRAME_OFF'][0]
                self.buttonSprite.image = self.images['PRESSED_BUTTON'][0]
                if self.pressFunction: self.pressFunction(self)

        elif eType == "RELEASED":
            if self.status == "PRESSED":
                self.status = "HOVERED"
                if active:
                    self.audioManager.playAudioByCode('switch_typeB_RELEASED_A')
                    self.setStatus(not self.switchStatus, animate=True, callStatusUpdateFunction=False)
                    if self.releaseFunction:      self.releaseFunction(self)
                    if self.statusUpdateFunction: self.statusUpdateFunction(self)

    def handleKeyEvent(self, event): pass

    def show(self):
        self.hidden = False
        self.frameSprite.visible = True
        self.buttonSprite.visible = True
        if (self.deactivated == True): self.inactiveMask.visible = True

    def hide(self):
        self.hidden = True
        self.frameSprite.visible = False
        self.buttonSprite.visible = False
        self.inactiveMask.visible = False

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y;
        self.frameSprite.position  = (self.xPos*self.scaler, self.yPos*self.scaler, self.frameSprite.z)
        if (self.align == 'horizontal'):
            if (self.switchStatus == True): self.buttonSprite.position = ((self.xPos + self.width - self.height * (1+self.buttonSizeFactor)/2) * self.scaler, (self.yPos + self.height * (1-self.buttonSizeFactor)/2) * self.scaler, self.buttonSprite.z)
            else:                           self.buttonSprite.position = ((self.xPos + self.height              * (1-self.buttonSizeFactor)/2) * self.scaler,              (self.yPos + self.height * (1-self.buttonSizeFactor)/2) * self.scaler, self.buttonSprite.z)
        elif (self.align == 'vertical'):
            if (self.switchStatus == True): self.buttonSprite.position = ((self.xPos + self.height * (1-self.buttonSizeFactor)/2) * self.scaler, (self.yPos + self.width - self.height * (1+self.buttonSizeFactor)/2) * self.scaler, self.buttonSprite.z)
            else:                           self.buttonSprite.position = ((self.xPos + self.height * (1-self.buttonSizeFactor)/2) * self.scaler, (self.yPos + self.height * (1-self.buttonSizeFactor)/2) * self.scaler,              self.buttonSprite.z)
        self.inactiveMask.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.inactiveMask.z)
        self.hitBox.reposition(xPos = self.xPos, yPos = self.yPos)

    def resize(self, width, height):
        self.width = width; self.height = height
        if (self.align == 'horizontal'):
            self.images['DEFAULT_FRAME_ON']  = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_DEFAULT@ON",  self.width*self.scaler, self.height*self.scaler)
            self.images['HOVERED_FRAME_ON']  = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_HOVERED@ON",  self.width*self.scaler, self.height*self.scaler)
            self.images['PRESSED_FRAME_ON']  = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_PRESSED@ON",  self.width*self.scaler, self.height*self.scaler)
            self.images['DEFAULT_FRAME_OFF'] = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_DEFAULT@OFF", self.width*self.scaler, self.height*self.scaler)
            self.images['HOVERED_FRAME_OFF'] = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_HOVERED@OFF", self.width*self.scaler, self.height*self.scaler)
            self.images['PRESSED_FRAME_OFF'] = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_PRESSED@OFF", self.width*self.scaler, self.height*self.scaler)
            self.images['DEFAULT_BUTTON']    = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_B_DEFAULT",     self.height*self.scaler*self.buttonSizeFactor, self.height*self.scaler*self.buttonSizeFactor)
            self.images['HOVERED_BUTTON']    = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_B_HOVERED",     self.height*self.scaler*self.buttonSizeFactor, self.height*self.scaler*self.buttonSizeFactor)
            self.images['PRESSED_BUTTON']    = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_B_PRESSED",     self.height*self.scaler*self.buttonSizeFactor, self.height*self.scaler*self.buttonSizeFactor)
            self.images['INACTIVEMASK']      = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_INACTIVEMASK",  self.width*self.scaler, self.height*self.scaler)
        elif (self.align == 'vertical'):
            self.images['DEFAULT_FRAME_ON']  = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_DEFAULT@ON",  self.height*self.scaler, self.width*self.scaler)
            self.images['HOVERED_FRAME_ON']  = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_HOVERED@ON",  self.height*self.scaler, self.width*self.scaler)
            self.images['PRESSED_FRAME_ON']  = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_PRESSED@ON",  self.height*self.scaler, self.width*self.scaler)
            self.images['DEFAULT_FRAME_OFF'] = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_DEFAULT@OFF", self.height*self.scaler, self.width*self.scaler)
            self.images['HOVERED_FRAME_OFF'] = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_HOVERED@OFF", self.height*self.scaler, self.width*self.scaler)
            self.images['PRESSED_FRAME_OFF'] = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_F_PRESSED@OFF", self.height*self.scaler, self.width*self.scaler)
            self.images['DEFAULT_BUTTON']    = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_B_DEFAULT",     self.height*self.scaler*self.buttonSizeFactor, self.height*self.scaler*self.buttonSizeFactor)
            self.images['HOVERED_BUTTON']    = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_B_HOVERED",     self.height*self.scaler*self.buttonSizeFactor, self.height*self.scaler*self.buttonSizeFactor)
            self.images['PRESSED_BUTTON']    = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_B_PRESSED",     self.height*self.scaler*self.buttonSizeFactor, self.height*self.scaler*self.buttonSizeFactor)
            self.images['INACTIVEMASK']      = self.imageManager.getImageByCode("switch_typeB_"+self.style+"_INACTIVEMASK",  self.height*self.scaler, self.width*self.scaler)

        if (self.switchStatus == True): self.frameSprite.image = self.images[self.status+'_FRAME_ON'][0]
        else:                           self.frameSprite.image = self.images[self.status+'_FRAME_OFF'][0]
        self.buttonSprite.image = self.images[self.status+'_BUTTON'][0]
        if (self.align == 'horizontal'):
            if (self.switchStatus == True): self.buttonSprite.position = ((self.xPos + self.width - self.height * (1+self.buttonSizeFactor)/2) * self.scaler, (self.yPos + self.height * (1-self.buttonSizeFactor)/2) * self.scaler, self.buttonSprite.z)
            else:                           self.buttonSprite.position = ((self.xPos + self.height              * (1-self.buttonSizeFactor)/2) * self.scaler,              (self.yPos + self.height * (1-self.buttonSizeFactor)/2) * self.scaler, self.buttonSprite.z)
        elif (self.align == 'vertical'):
            if (self.switchStatus == True): self.buttonSprite.position = ((self.xPos + self.height * (1-self.buttonSizeFactor)/2) * self.scaler, (self.yPos + self.width - self.height * (1+self.buttonSizeFactor)/2) * self.scaler, self.buttonSprite.z)
            else:                           self.buttonSprite.position = ((self.xPos + self.height * (1-self.buttonSizeFactor)/2) * self.scaler, (self.yPos + self.height * (1-self.buttonSizeFactor)/2) * self.scaler,              self.buttonSprite.z)
        self.inactiveMask.image = self.images['INACTIVEMASK'][0]
        if (self.align == 'horizontal'): self.hitBox.resize(width = self.width,  height = self.height)
        elif (self.align == 'vertical'): self.hitBox.resize(width = self.height, height = self.width)

    def activate(self):
        self.deactivated = False
        self.inactiveMask.visible = False
        if self.switchStatus: self.frameSprite.image = self.images[f'{self.status}_FRAME_ON'][0]
        else:                 self.frameSprite.image = self.images[f'{self.status}_FRAME_OFF'][0]
        self.buttonSprite.image = self.images[f'{self.status}_BUTTON'][0]

    def deactivate(self):
        self.deactivated = True
        if (self.hidden == False): self.inactiveMask.visible = True
        
    def setName(self, name): self.name = name
    def getName(self): return self.name
    def isTouched(self, mouseX, mouseY): return self.hitBox.isTouched(mouseX, mouseY)
    def isHidden(self): return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        self.images['DEFAULT_FRAME_ON']  = self.imageManager.getImageByLoadIndex(self.images['DEFAULT_FRAME_ON'][1])
        self.images['HOVERED_FRAME_ON']  = self.imageManager.getImageByLoadIndex(self.images['HOVERED_FRAME_ON'][1])
        self.images['PRESSED_FRAME_ON']  = self.imageManager.getImageByLoadIndex(self.images['PRESSED_FRAME_ON'][1])
        self.images['DEFAULT_FRAME_OFF'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT_FRAME_OFF'][1])
        self.images['HOVERED_FRAME_OFF'] = self.imageManager.getImageByLoadIndex(self.images['HOVERED_FRAME_OFF'][1])
        self.images['PRESSED_FRAME_OFF'] = self.imageManager.getImageByLoadIndex(self.images['PRESSED_FRAME_OFF'][1])
        self.images['DEFAULT_BUTTON']    = self.imageManager.getImageByLoadIndex(self.images['DEFAULT_BUTTON'][1])
        self.images['HOVERED_BUTTON']    = self.imageManager.getImageByLoadIndex(self.images['HOVERED_BUTTON'][1])
        self.images['PRESSED_BUTTON']    = self.imageManager.getImageByLoadIndex(self.images['PRESSED_BUTTON'][1])
        if (self.switchStatus == True): self.frameSprite.image = self.images[self.status+"_FRAME_ON"][0]
        else:                           self.frameSprite.image = self.images[self.status+"_FRAME_OFF"][0]
        self.buttonSprite.image = self.images[self.status+"_BUTTON"][0]

    def on_LanguageUpdate(self, **kwargs): pass

    def getStatus(self): return self.switchStatus

    def setStatus(self, status, animate = False, callStatusUpdateFunction = True):
        _switchStatus_prev = self.switchStatus
        self.switchStatus = status
        if (animate == True):
            if (status == True): self.frameSprite.image = self.images[self.status+'_FRAME_ON'][0]
            else:                self.frameSprite.image = self.images[self.status+'_FRAME_OFF'][0]
            self.animationTimer = 0; self.animating = True
        else:
            if (self.align == 'horizontal'):
                if (self.switchStatus == True): self.frameSprite.image = self.images[self.status+'_FRAME_ON'][0];  self.buttonSprite.x = (self.xPos            + self.height*(1-self.buttonSizeFactor)/2+(self.width-self.height)) * self.scaler
                else:                           self.frameSprite.image = self.images[self.status+'_FRAME_OFF'][0]; self.buttonSprite.x = (self.xPos+self.width - self.height*(1+self.buttonSizeFactor)/2-(self.width-self.height)) * self.scaler
            elif (self.align == 'vertical'):
                if (self.switchStatus == True): self.frameSprite.image = self.images[self.status+'_FRAME_ON'][0];  self.buttonSprite.y = (self.yPos            + self.height*(1-self.buttonSizeFactor)/2+(self.width-self.height)) * self.scaler
                else:                           self.frameSprite.image = self.images[self.status+'_FRAME_OFF'][0]; self.buttonSprite.y = (self.yPos+self.width - self.height*(1+self.buttonSizeFactor)/2-(self.width-self.height)) * self.scaler
            self.buttonSprite.image = self.images[self.status+'_BUTTON'][0]
        if ((_switchStatus_prev != self.switchStatus) and (callStatusUpdateFunction == True) and (self.statusUpdateFunction != None)): self.statusUpdateFunction(self)
        
    def getGroupRequirement(): return 2
#GUIO - 'switch_typeB' END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
