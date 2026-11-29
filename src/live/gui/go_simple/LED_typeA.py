import pyglet

#GUIO - 'LED_typeA' -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class LED_typeA:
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
        self.style = kwargs.get('style', 'styleA')

        #Functional Object Parameters
        self.images = {'DEFAULT': self.imageManager.getImageByCode("LED_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler),
                       'LED':     self.imageManager.getImageByCode("LED_typeA_"+self.style+"_LED",     self.width*self.scaler, self.height*self.scaler)}
        self.frameSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT'][0], batch = self.batch, group = self.group_0)
        self.LEDSprite   = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['LED'][0],     batch = self.batch, group = self.group_1)
        self.LEDColor = [0, 0, 0, 0]; self.LEDSprite.color = (self.LEDColor[0], self.LEDColor[1], self.LEDColor[2]); self.LEDSprite.opacity = self.LEDColor[3]

        self.mode = kwargs.get('mode', False)
        self.hidden = False

        self.setMode(self.mode)

    def process(self, t_elapsed_ns): pass

    def handleMouseEvent(self, event): pass
    def handleKeyEvent(self, event): pass

    def show(self):
        self.hidden = False
        self.frameSprite.visible = True
        if (self.mode == True): self.LEDSprite.visible = True

    def hide(self):
        self.hidden = True
        self.frameSprite.visible = False
        self.LEDSprite.visible = False

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y
        self.frameSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.frameSprite.z)
        self.LEDSprite.position   = (self.xPos*self.scaler, self.yPos*self.scaler, self.LEDSprite.z)

    def resize(self, width, height):
        self.width = width; self.height = height
        self.images['DEFAULT'] = self.imageManager.getImageByCode("LED_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler)
        self.images['LED']     = self.imageManager.getImageByCode("LED_typeA_"+self.style+"_LED",     self.width*self.scaler, self.height*self.scaler)
        self.frameSprite.image = self.images['DEFAULT'][0]
        self.LEDSprite.image   = self.images['LED'][0]

    def setMode(self, mode = 'toggle'):
        if (mode == True):
            self.mode = True
            if (self.hidden == False): self.LEDSprite.visible = True
        elif (mode == False):
            self.mode = False
            if (self.hidden == False): self.LEDSprite.visible = False
        elif (mode == 'toggle'):
            self.mode = not(self.mode)
            if (self.hidden == False): 
                if   (self.mode == True):  self.LEDSprite.visible = True
                elif (self.mode == False): self.LEDSprite.visible = False
                
    def setName(self, name): self.name = name
    def getName(self): return self.name
    def isTouched(self, mouseX, mouseY): return False
    def isHidden(self): return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        self.images['DEFAULT'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT'][1])
        self.images['LED']     = self.imageManager.getImageByLoadIndex(self.images['LED'][1])
        self.frameSprite.image = self.images['DEFAULT'][0]
        self.LEDSprite.image   = self.images['LED'][0]
        self.LEDSprite.color = (self.LEDColor[0], self.LEDColor[1], self.LEDColor[2]); self.LEDSprite.opacity = self.LEDColor[3]
    def on_LanguageUpdate(self, **kwargs): pass

    def updateColor(self, rValue = None, gValue = None, bValue = None, aValue = None):
        if ((rValue != None) and (0 <= rValue) and (rValue <= 255)): self.LEDColor[0] = rValue
        if ((gValue != None) and (0 <= gValue) and (gValue <= 255)): self.LEDColor[1] = gValue
        if ((bValue != None) and (0 <= bValue) and (bValue <= 255)): self.LEDColor[2] = bValue
        if ((aValue != None) and (0 <= aValue) and (aValue <= 255)): self.LEDColor[3] = aValue
        self.LEDSprite.color = (self.LEDColor[0], self.LEDColor[1], self.LEDColor[2]); self.LEDSprite.opacity = self.LEDColor[3]

    def getColor(self): return self.LEDColor
        
    def getGroupRequirement(): return 1
#GUIO - 'LED_typeA' END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
