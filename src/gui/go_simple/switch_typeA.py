from gui.go_base import hit_boxes

import pyglet

#GUIO - 'switch_typeA' ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class switch_typeA:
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
        self.style = kwargs.get('style', 'styleA')
        self.hitBox = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.width, self.height)

        #Functional Object Parameters
        self.hoverFunction        = kwargs.get('hoverFunction',       None)
        self.hoverEscapeFunction  = kwargs.get('hoverEscapeFunction', None)
        self.pressFunction        = kwargs.get('pressFunction',       None)
        self.releaseFunction      = kwargs.get('releaseFunction',     None)
        self.statusUpdateFunction = kwargs.get('statusUpdateFunction', None)
        
        self.switchStatus = kwargs.get('switchStatus', False)

        self.images = {'DEFAULT_FRAME':  self.imageManager.getImageByCode("switch_typeA_"+self.style+"_F_DEFAULT", self.width*self.scaler, self.height*self.scaler),
                       'HOVERED_FRAME':  self.imageManager.getImageByCode("switch_typeA_"+self.style+"_F_HOVERED", self.width*self.scaler, self.height*self.scaler),
                       'PRESSED_FRAME':  self.imageManager.getImageByCode("switch_typeA_"+self.style+"_F_PRESSED", self.width*self.scaler, self.height*self.scaler),
                       'DEFAULT_BUTTON': self.imageManager.getImageByCode("switch_typeA_"+self.style+"_B_DEFAULT", self.width*self.scaler, self.height*self.scaler),
                       'HOVERED_BUTTON': self.imageManager.getImageByCode("switch_typeA_"+self.style+"_B_HOVERED", self.width*self.scaler, self.height*self.scaler),
                       'PRESSED_BUTTON': self.imageManager.getImageByCode("switch_typeA_"+self.style+"_B_PRESSED", self.width*self.scaler, self.height*self.scaler),
                       'INACTIVEMASK': self.imageManager.getImageByCode("switch_typeA_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler)}
        
        self.frameSprite  = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT_FRAME'][0], batch = self.batch, group = self.group_0)
        self.buttonSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT_BUTTON'][0], batch = self.batch, group = self.group_1)
        if (self.switchStatus == True): self.buttonSprite.visible = True
        else:                           self.buttonSprite.visible = False
        self.inactiveMask = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['INACTIVEMASK'][0], batch = self.batch, group = self.group_2); self.inactiveMask.visible = False
        
        self.status = 'DEFAULT'
        self.hidden = False; self.deactivated = False
        self.setStatus(self.switchStatus, callStatusUpdateFunction = False)

    def process(self, t_elapsed_ns): pass

    def handleMouseEvent(self, event):
        eType = event['eType']
        active = not (self.deactivated or self.hidden)

        if eType == "HOVERENTERED":
            self.status = "HOVERED"
            if active:
                self.audioManager.playAudioByCode('switch_typeA_HOVERED_A')
                self.frameSprite.image = self.images['HOVERED_FRAME'][0]
                if self.switchStatus: self.buttonSprite.image = self.images['HOVERED_BUTTON'][0]
                if self.hoverFunction: self.hoverFunction(self)

        elif eType == "HOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                self.frameSprite.image = self.images['DEFAULT_FRAME'][0]
                if self.switchStatus: self.buttonSprite.image = self.images['DEFAULT_BUTTON'][0]

        elif eType == "DHOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                self.frameSprite.image = self.images['DEFAULT_FRAME'][0]
                if self.switchStatus: self.buttonSprite.image = self.images['DEFAULT_BUTTON'][0]

        elif eType == "PRESSED":
            self.status = "PRESSED"
            if active:
                self.audioManager.playAudioByCode('switch_typeA_PRESSED_A')
                self.frameSprite.image = self.images['PRESSED_FRAME'][0]
                if self.switchStatus: self.buttonSprite.image = self.images['PRESSED_BUTTON'][0]
                if self.pressFunction: self.pressFunction(self)

        elif eType == "RELEASED":
            if self.status == "PRESSED":
                self.switchStatus = not self.switchStatus
                self.status = "HOVERED"
                if active:
                    self.audioManager.playAudioByCode('switch_typeA_RELEASED_A')
                    self.frameSprite.image = self.images['HOVERED_FRAME'][0]
                    if self.switchStatus: self.buttonSprite.visible = True; self.buttonSprite.image = self.images['HOVERED_BUTTON'][0]
                    else:                 self.buttonSprite.visible = False
                    if self.releaseFunction:      self.releaseFunction(self)
                    if self.statusUpdateFunction: self.statusUpdateFunction(self)

    def handleKeyEvent(self, event): pass

    def show(self):
        self.hidden = False
        self.frameSprite.visible = True
        if (self.switchStatus == True): self.buttonSprite.visible = True
        if (self.deactivated == True): self.inactiveMask.visible = True

    def hide(self):
        self.hidden = True
        self.frameSprite.visible = False
        self.buttonSprite.visible = False
        self.inactiveMask.visible = False

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y;
        self.frameSprite.position  = (self.xPos*self.scaler, self.yPos*self.scaler, self.frameSprite.z)
        self.buttonSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.buttonSprite.z)
        self.inactiveMask.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.inactiveMask.z)
        self.hitBox.reposition(xPos = self.xPos, yPos = self.yPos)

    def resize(self, width, height):
        self.width = width; self.height = height
        self.images['DEFAULT_FRAME']  = self.imageManager.getImageByCode("switch_typeA_"+self.style+"_F_DEFAULT",    self.width*self.scaler, self.height*self.scaler)
        self.images['HOVERED_FRAME']  = self.imageManager.getImageByCode("switch_typeA_"+self.style+"_F_HOVERED",    self.width*self.scaler, self.height*self.scaler)
        self.images['PRESSED_FRAME']  = self.imageManager.getImageByCode("switch_typeA_"+self.style+"_F_PRESSED",    self.width*self.scaler, self.height*self.scaler)
        self.images['DEFAULT_BUTTON'] = self.imageManager.getImageByCode("switch_typeA_"+self.style+"_B_DEFAULT",    self.width*self.scaler, self.height*self.scaler)
        self.images['HOVERED_BUTTON'] = self.imageManager.getImageByCode("switch_typeA_"+self.style+"_B_HOVERED",    self.width*self.scaler, self.height*self.scaler)
        self.images['PRESSED_BUTTON'] = self.imageManager.getImageByCode("switch_typeA_"+self.style+"_B_PRESSED",    self.width*self.scaler, self.height*self.scaler)
        self.images['INACTIVEMASK']   = self.imageManager.getImageByCode("switch_typeA_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler)
        self.frameSprite.image  = self.images[self.status+'_FRAME'][0]
        self.buttonSprite.image = self.images[self.status+'_BUTTON'][0]
        self.inactiveMask.image = self.images['INACTIVEMASK'][0]
        self.hitBox.resize(width = self.width, height = self.height)
        
    def activate(self):
        self.deactivated = False
        self.inactiveMask.visible = False
        self.frameSprite.image = self.images[f'{self.status}_FRAME'][0]
        if self.switchStatus:
            self.buttonSprite.visible = True
            self.buttonSprite.image = self.images[f'{self.status}_BUTTON'][0]
        else:
            self.buttonSprite.visible = False

    def deactivate(self):
        self.deactivated = True
        if (self.hidden == False): self.inactiveMask.visible = True
        
    def setName(self, name): self.name = name
    def getName(self): return self.name
    def isTouched(self, mouseX, mouseY): return self.hitBox.isTouched(mouseX, mouseY)
    def isHidden(self): return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        self.images['DEFAULT_FRAME'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT_FRAME'][1])
        self.images['HOVERED_FRAME'] = self.imageManager.getImageByLoadIndex(self.images['HOVERED_FRAME'][1])
        self.images['PRESSED_FRAME'] = self.imageManager.getImageByLoadIndex(self.images['PRESSED_FRAME'][1])
        self.images['DEFAULT_BUTTON'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT_BUTTON'][1])
        self.images['HOVERED_BUTTON'] = self.imageManager.getImageByLoadIndex(self.images['HOVERED_BUTTON'][1])
        self.images['PRESSED_BUTTON'] = self.imageManager.getImageByLoadIndex(self.images['PRESSED_BUTTON'][1])
        self.frameSprite.image  = self.images[self.status+"_FRAME"][0]
        self.buttonSprite.image = self.images[self.status+"_BUTTON"][0]
    def on_LanguageUpdate(self, **kwargs): pass

    def getStatus(self): return self.switchStatus

    def setStatus(self, status, callStatusUpdateFunction = True):
        if (status != self.switchStatus):
            self.switchStatus = status
            self.frameSprite.image = self.images[self.status+'_FRAME'][0]
            if (self.switchStatus == True): self.buttonSprite.visible = True; self.buttonSprite.image = self.images[self.status+'_BUTTON'][0]
            else:                           self.buttonSprite.visible = False
            if ((callStatusUpdateFunction == True) and (self.statusUpdateFunction != None)): self.statusUpdateFunction(self)
        
    def getGroupRequirement(): return 2
#GUIO - 'switch_typeA' END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
