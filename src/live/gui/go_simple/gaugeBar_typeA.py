import pyglet

#GUIO - 'gaugeBar_typeA' --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class gaugeBar_typeA:
    def __init__(self, **kwargs):
        #Default Graphics Parameters
        self.scaler = kwargs['scaler']; self.batch = kwargs['batch']
        
        groupOrder = kwargs.get('groupOrder', None)
        if (groupOrder == None):
            self.group_0 = kwargs['group_0']
            self.group_1 = kwargs['group_1']
            self.groupOrder = self.group_0.order
        else:
            self.groupOrder = groupOrder
            self.group_0 = pyglet.graphics.Group(order = self.groupOrder)
            self.group_1 = pyglet.graphics.Group(order = self.groupOrder+1)

        self.imageManager  = kwargs['imageManager']
        self.audioManager  = kwargs['audioManager']
        self.visualManager = kwargs['visualManager']
        
        self.name = kwargs.get('name', None)
        self.xPos = kwargs.get('xPos', 0); self.yPos = kwargs.get('yPos', 0)
        self.width = kwargs.get('width', 0); self.height = kwargs.get('height', 0)
        self.align = kwargs.get('align', 'horizontal')
        self.style = kwargs.get('style', None)

        #Functional Object Parameters
        if (self.align == 'horizontal'):
            self.images = {'DEFAULT': self.imageManager.getImageByCode("gaugeBar_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler),
                           'GAUGE':   self.imageManager.getImageByCode("gaugeBar_typeA_"+self.style+"_GAUGE",   self.width*self.scaler, self.height*self.scaler)}
        elif (self.align == 'vertical'):
            self.images = {'DEFAULT': self.imageManager.getImageByCode("gaugeBar_typeA_"+self.style+"_DEFAULT", self.height*self.scaler, self.width*self.scaler),
                           'GAUGE':   self.imageManager.getImageByCode("gaugeBar_typeA_"+self.style+"_GAUGE",   self.height*self.scaler, self.width*self.scaler)}

        self.images['GAUGE_REGIONAL'] = pyglet.image.ImageDataRegion(0, 0, 1, 1, image_data = self.images['GAUGE'][0])
        self.frameSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT'][0], batch = self.batch, group = self.group_0)
        self.gaugeSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['GAUGE'][0],   batch = self.batch, group = self.group_1)
        self.gaugeColor = list(kwargs.get('gaugeColor', (70, 150, 255, 255))); self.gaugeSprite.color = (self.gaugeColor[0], self.gaugeColor[1], self.gaugeColor[2]); self.gaugeSprite.opacity = self.gaugeColor[3]

        self.gaugeValue = kwargs.get('value', 50)
        self.updateGaugeValue(self.gaugeValue)

        self.hidden = False

    def process(self, t_elapsed_ns): pass
    def handleMouseEvent(self, event): pass
    def handleKeyEvent(self, event): pass

    def show(self):
        self.hidden = False
        self.frameSprite.visible = True
        if (0 < self.gaugeValue): self.gaugeSprite.visible = True

    def hide(self):
        self.hidden = True
        self.frameSprite.visible = False
        self.gaugeSprite.visible = False

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y
        self.frameSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.frameSprite.z)
        self.gaugeSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.gaugeSprite.z)

    def resize(self, width, height):
        self.width = width; self.height = height
        if (self.align == 'horizontal'):
            self.images['DEFAULT'] = self.imageManager.getImageByCode("gaugeBar_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler)
            self.images['GAUGE']   = self.imageManager.getImageByCode("gaugeBar_typeA_"+self.style+"_GAUGE",   self.width*self.scaler, self.height*self.scaler)
        elif (self.align == 'vertical'):
            self.images['DEFAULT'] = self.imageManager.getImageByCode("gaugeBar_typeA_"+self.style+"_DEFAULT", self.height*self.scaler, self.width*self.scaler)
            self.images['GAUGE']   = self.imageManager.getImageByCode("gaugeBar_typeA_"+self.style+"_GAUGE",   self.height*self.scaler, self.width*self.scaler)
        self.frameSprite.image = self.images['DEFAULT'][0]
        self.updateGaugeValue(self.gaugeValue)
        
    def setName(self, name): self.name = name
    def getName(self): return self.name
    def isTouched(self, mouseX, mouseY): return False
    def isHidden(self): return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        self.images['DEFAULT'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT'][1])
        self.images['GAUGE']   = self.imageManager.getImageByLoadIndex(self.images['GAUGE'][1])
        self.images['GAUGE_REGIONAL'] = pyglet.image.ImageDataRegion(0, 0, 1, 1, image_data = self.images['GAUGE'][0])
        self.frameSprite.image = self.images['DEFAULT'][0]
        self.gaugeSprite.color = (self.gaugeColor[0], self.gaugeColor[1], self.gaugeColor[2]); self.gaugeSprite.opacity = self.gaugeColor[3]
        self.updateGaugeValue(self.gaugeValue)
    def on_LanguageUpdate(self, **kwargs): pass

    def updateGaugeColor(self, rValue = None, gValue = None, bValue = None, aValue = None):
        if ((rValue != None) and (0 <= rValue) and (rValue <= 255)): self.gaugeColor[0] = rValue
        if ((gValue != None) and (0 <= gValue) and (gValue <= 255)): self.gaugeColor[1] = gValue
        if ((bValue != None) and (0 <= bValue) and (bValue <= 255)): self.gaugeColor[2] = bValue
        if ((aValue != None) and (0 <= aValue) and (aValue <= 255)): self.gaugeColor[3] = aValue
        self.gaugeSprite.color = (self.gaugeColor[0], self.gaugeColor[1], self.gaugeColor[2]); self.gaugeSprite.opacity = self.gaugeColor[3]

    def updateGaugeValue(self, gaugeValue):
        if ((0 <= gaugeValue) and (gaugeValue <= 100)):
            self.gaugeValue = gaugeValue
            if (self.align == 'horizontal'):
                clipLength = round(self.images['GAUGE'][0].width*self.gaugeValue/100)
                if (clipLength == 0): self.gaugeSprite.visible = False
                else:                 
                    self.images['GAUGE_REGIONAL'] = pyglet.image.ImageDataRegion(0, 0, clipLength, self.images['GAUGE'][0].height, self.images['GAUGE'][0])
                    if ((self.gaugeSprite.visible == False) and (self.hidden == False)): self.gaugeSprite.visible = True
            elif (self.align == 'vertical'):
                clipLength = round(self.images['GAUGE'][0].height*self.gaugeValue/100)
                if (clipLength == 0): self.gaugeSprite.visible = False
                else:                 
                    self.images['GAUGE_REGIONAL'] = pyglet.image.ImageDataRegion(0, 0, self.images['GAUGE'][0].width, clipLength, self.images['GAUGE'][0])
                    if ((self.gaugeSprite.visible == False) and (self.hidden == False)): self.gaugeSprite.visible = True
            self.gaugeSprite.image = self.images['GAUGE_REGIONAL']
        
    def getGroupRequirement(): return 1
#GUIO - 'gaugeBar_typeA' END ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
