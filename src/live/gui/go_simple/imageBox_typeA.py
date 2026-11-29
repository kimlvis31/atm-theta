import pyglet

#GUIO - 'imageBox_typeA' --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class imageBox_typeA:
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
        self.visualManager = kwargs['visualManager']
        
        self.name = kwargs.get('name', None)
        self.xPos = kwargs.get('xPos', 0); self.yPos = kwargs.get('yPos', 0)
        self.width = kwargs.get('width', 0); self.height = kwargs.get('height', 0)
        self.style = kwargs.get('style', None); self.imageName = kwargs.get('image', None)
        
        self.images = {'#dti#': self.imageManager.getImage('#dti#.png')}
        if (self.style != None):
            self.images['DEFAULT'] = self.imageManager.getImageByCode("imageBox_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler)
            self.frameSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT'][0], batch = self.batch, group = self.group_0)

        if (self.imageName == None): 
            self.displayImage = None
            self.imageSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['#dti#'], batch = self.batch, group = self.group_1)
        else:                        
            if (self.style == None):
                self.displayImage = self.imageManager.getImage(self.imageName, (round(self.width*self.scaler), round(self.height*self.scaler)))
                self.imageSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.displayImage, batch = self.batch, group = self.group_1)
            else:
                self.displayImage = self.imageManager.getImage(self.imageName, (round(self.width*self.scaler-6), round(self.height*self.scaler-6)))
                self.imageSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler + 3, y = self.yPos * self.scaler + 3, img = self.displayImage, batch = self.batch, group = self.group_1)

        self.appliedImageRGBA = [self.imageSprite.color[0], self.imageSprite.color[1], self.imageSprite.color[2], self.imageSprite.opacity]

        self.hidden = False

    def process(self, t_elapsed_ns): pass
    def handleMouseEvent(self, event): pass
    def handleKeyEvent(self, event): pass

    def show(self):
        self.hidden = False
        self.imageSprite.visible = True
        if (self.style != None): self.frameSprite.visible = True

    def hide(self):
        self.hidden = True
        self.imageSprite.visible = False
        if (self.style != None): self.frameSprite.visible = False

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y;
        self.frameSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.frameSprite.z)
        if (self.style == None): self.imageSprite.position = (self.xPos*self.scaler,   self.yPos*self.scaler,   self.imageSprite.z)
        else:                    self.imageSprite.position = (self.xPos*self.scaler+3, self.yPos*self.scaler+3, self.imageSprite.z)

    def resize(self, width, height):
        self.width = width; self.height = height
        if (self.style == None): self.displayImage = self.imageManager.getImage(self.imageName, (round(self.width*self.scaler),   round(self.height*self.scaler)))
        else:                    self.displayImage = self.imageManager.getImage(self.imageName, (round(self.width*self.scaler-6), round(self.height*self.scaler-6)))
        self.imageSprite.image = self.displayImage
        if (self.style != None):
            self.images['DEFAULT'] = self.imageManager.getImageByCode("imageBox_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler)
            self.frameSprite.image = self.images['DEFAULT'][0]

    def updateImage(self, image):
        self.imageName = image
        if (self.style == None): self.displayImage = self.imageManager.getImage(self.imageName, (round(self.width*self.scaler),   round(self.height*self.scaler)))
        else:                    self.displayImage = self.imageManager.getImage(self.imageName, (round(self.width*self.scaler-6), round(self.height*self.scaler-6)))
        self.imageSprite.image = self.displayImage
        self.imageSprite.color   = (self.appliedImageRGBA[0], self.appliedImageRGBA[1], self.appliedImageRGBA[2])
        self.imageSprite.opacity = self.appliedImageRGBA[3]

    def editImageRGBA(self, rgba):
        self.imageSprite.color = (rgba[0], rgba[1], rgba[2]); self.imageSprite.opacity = rgba[3]
        self.appliedImageRGBA = [self.imageSprite.color[0], self.imageSprite.color[1], self.imageSprite.color[2], self.imageSprite.opacity]
        
    def setName(self, name): self.name = name
    def getName(self): return self.name
    def isTouched(self, mouseX, mouseY): return False
    def isHidden(self): return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        if (self.style != None): 
            self.images['DEFAULT'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT'][1])
            self.frameSprite.image = self.images['DEFAULT'][0]
        self.imageSprite.color = (self.appliedImageRGBA[0], self.appliedImageRGBA[1], self.appliedImageRGBA[2]); self.imageSprite.opacity = self.appliedImageRGBA[3]
    def on_LanguageUpdate(self, **kwargs): pass
        
    def getGroupRequirement(): return 1
#GUIO - 'passiveGraphics_typeA' END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
