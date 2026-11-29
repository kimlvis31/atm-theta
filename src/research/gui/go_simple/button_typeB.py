from gui.go_base import hit_boxes

import pyglet

#GUIO - 'button_typeB' ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class button_typeB:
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
        self.imageName = kwargs.get('image', None); self.imageSize = kwargs.get('imageSize', (0.5, 0.5)); self.imageRGBA = kwargs.get('imageRGBA', self.visualManager.getFromColorTable('ICON_COLORING'))
        self.hitBox = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.width, self.height)

        #Functional Object Parameters
        self.hoverFunction       = kwargs.get('hoverFunction',       None)
        self.hoverEscapeFunction = kwargs.get('hoverEscapeFunction', None)
        self.pressFunction       = kwargs.get('pressFunction',       None)
        self.releaseFunction     = kwargs.get('releaseFunction',     None)
        
        self.images = {'DEFAULT':      self.imageManager.getImageByCode("button_typeB_"+self.style+"_DEFAULT",      self.width*self.scaler, self.height*self.scaler),
                       'HOVERED':      self.imageManager.getImageByCode("button_typeB_"+self.style+"_HOVERED",      self.width*self.scaler, self.height*self.scaler),
                       'PRESSED':      self.imageManager.getImageByCode("button_typeB_"+self.style+"_PRESSED",      self.width*self.scaler, self.height*self.scaler),
                       'INACTIVEMASK': self.imageManager.getImageByCode("button_typeB_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler)}

        self.buttonSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT'][0], batch = self.batch, group = self.group_0)
        if (self.imageName != None):
            self.displayImage = self.imageManager.getImage(self.imageName, (round(self.imageSize[0]*self.scaler), round(self.imageSize[1]*self.scaler)))
            self.imageSprite = pyglet.sprite.Sprite(x = (self.xPos+self.width/2)*self.scaler-self.displayImage.width/2, y = (self.yPos+self.height/2)*self.scaler-self.displayImage.height/2, img = self.displayImage, batch = self.batch, group = self.group_1)
            if (self.imageRGBA != None): self.imageSprite.color = (self.imageRGBA[0], self.imageRGBA[1], self.imageRGBA[2]); self.imageSprite.opacity = self.imageRGBA[3]
        self.inactiveMask = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['INACTIVEMASK'][0], batch = self.batch, group = self.group_2); self.inactiveMask.visible = False
        
        self.status = "DEFAULT"
        self.hidden = False; self.deactivated = False

    def process(self, t_elapsed_ns): pass

    def handleMouseEvent(self, event):
        eType = event['eType']
        active = not (self.deactivated or self.hidden)

        if eType == "HOVERENTERED":
            self.status = "HOVERED"
            if active:
                self.audioManager.playAudioByCode('button_typeB_HOVERED_A')
                self.buttonSprite.image = self.images[self.status][0]
                if self.hoverFunction: self.hoverFunction(self)

        elif eType == "HOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                self.buttonSprite.image = self.images[self.status][0]
                if self.hoverEscapeFunction: self.hoverEscapeFunction(self)

        elif eType == "DHOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                self.buttonSprite.image = self.images[self.status][0]

        elif eType == "PRESSED":
            self.status = "PRESSED"
            if active:
                self.audioManager.playAudioByCode('button_typeB_PRESSED_A')
                self.buttonSprite.image = self.images[self.status][0]
                if self.pressFunction: self.pressFunction(self)

        elif eType == "RELEASED":
            if self.status == "PRESSED":
                self.status = "HOVERED"
                if active:
                    self.audioManager.playAudioByCode('button_typeB_RELEASED_A')
                    self.buttonSprite.image = self.images[self.status][0]
                    if self.releaseFunction: self.releaseFunction(self)

    def handleKeyEvent(self, event): pass

    def show(self):
        self.hidden = False
        self.buttonSprite.visible = True
        self.imageSprite.visible  = True
        if (self.deactivated == True): self.inactiveMask.visible = True

    def hide(self):
        self.hidden = True
        self.buttonSprite.visible = False
        self.imageSprite.visible  = False
        self.inactiveMask.visible = False

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y;
        self.buttonSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.buttonSprite.z)
        self.inactiveMask.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.inactiveMask.z)
        if (self.imageName != None): self.imageSprite.position = ((self.xPos+self.width/2)*self.scaler-self.displayImage.width/2, (self.yPos+self.height/2)*self.scaler-self.displayImage.height/2, self.imageSprite.z)
        self.hitBox.reposition(xPos = self.xPos, yPos = self.yPos)

    def resize(self, width, height, newImageSize = None):
        self.width = width; self.height = height
        if (self.imageName != None):
            if (newImageSize != None): self.imageSize = newImageSize
            self.displayImage = self.imageManager.getImage(self.imageName, (round(self.imageSize[0]*self.scaler), round(self.imageSize[1]*self.scaler)))
            self.imageSprite.image = self.displayImage
            if (self.imageRGBA != None): self.imageSprite.color = (self.imageRGBA[0], self.imageRGBA[1], self.imageRGBA[2]); self.imageSprite.opacity = self.imageRGBA[3]
            self.imageSprite.position = ((self.xPos+self.width/2)*self.scaler-self.displayImage.width/2, (self.yPos+self.height/2)*self.scaler-self.displayImage.height/2, self.imageSprite.z)
        self.images['DEFAULT'] = self.imageManager.getImageByCode("button_typeB_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler)
        self.images['HOVERED'] = self.imageManager.getImageByCode("button_typeB_"+self.style+"_HOVERED", self.width*self.scaler, self.height*self.scaler)
        self.images['PRESSED'] = self.imageManager.getImageByCode("button_typeB_"+self.style+"_PRESSED", self.width*self.scaler, self.height*self.scaler)
        self.images['INACTIVEMASK'] = self.imageManager.getImageByCode("button_typeB_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler)
        self.buttonSprite.image = self.images[self.status][0]
        self.inactiveMask.image = self.images['INACTIVEMASK'][0]
        self.hitBox.resize(width = self.width, height = self.height)

    def activate(self):
        if (self.hidden == False):
            self.inactiveMask.visible = False
            self.buttonSprite.image = self.images[self.status][0]
        self.deactivated = False

    def deactivate(self):
        if (self.hidden == False):
            self.inactiveMask.visible = True
        self.deactivated = True
        
    def setName(self, name): self.name = name
    def getName(self): return self.name
    def isTouched(self, mouseX, mouseY): return self.hitBox.isTouched(mouseX, mouseY)
    def isHidden(self): return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        self.images['DEFAULT'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT'][1])
        self.images['HOVERED'] = self.imageManager.getImageByLoadIndex(self.images['HOVERED'][1])
        self.images['PRESSED'] = self.imageManager.getImageByLoadIndex(self.images['PRESSED'][1])
        self.imageRGBA = self.visualManager.getFromColorTable('ICON_COLORING')
        self.buttonSprite.image = self.images[self.status][0]
        if (self.imageRGBA != None): self.imageSprite.color = (self.imageRGBA[0], self.imageRGBA[1], self.imageRGBA[2]); self.imageSprite.opacity = self.imageRGBA[3]
    def on_LanguageUpdate(self, **kwargs): pass
        
    def getGroupRequirement(): return 2
#GUIO - 'button_typeB' END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
