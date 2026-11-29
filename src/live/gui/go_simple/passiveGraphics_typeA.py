import pyglet

#GUIO - 'passiveGraphics_typeA' -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class passiveGraphics_typeA:
    def __init__(self, **kwargs):
        #Default Graphics Parameters
        self.scaler = kwargs['scaler']; self.batch = kwargs['batch']

        groupOrder = kwargs.get('groupOrder', None)
        if (groupOrder == None):
            self.group_0 = kwargs['group_0']
            self.groupOrder = self.group_0.order
        else:
            self.groupOrder = groupOrder
            self.group_0 = pyglet.graphics.Group(order = self.groupOrder)

        self.imageManager  = kwargs['imageManager']
        self.audioManager  = kwargs['audioManager']
        self.visualManager = kwargs['visualManager']

        self.name = kwargs.get('name', None)
        self.xPos = kwargs.get('xPos', 0); self.yPos = kwargs.get('yPos', 0)
        self.width = kwargs.get('width', 0); self.height = kwargs.get('height', 0)
        self.style = kwargs.get('style', 'styleA')
        
        self.images = {'DEFAULT': self.imageManager.getImageByCode("passiveGraphics_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler)}

        self.graphicsSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT'][0], batch = self.batch, group = self.group_0)

        self.status = 'DEFAULT'
        self.hidden = False

    def process(self, t_elapsed_ns): pass
    def handleMouseEvent(self, event): pass
    def handleKeyEvent(self, event): pass

    def show(self):
        self.hidden = False
        self.graphicsSprite.visible = True

    def hide(self):
        self.hidden = True
        self.graphicsSprite.visible = False

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y;
        self.graphicsSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.graphicsSprite.z)

    def resize(self, width, height):
        self.width = width; self.height = height
        self.images['DEFAULT'] = self.imageManager.getImageByCode("passiveGraphics_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler)
        self.graphicsSprite.image = self.images['DEFAULT'][0]
        self.graphicsSprite.width = self.width*self.scaler; self.graphicsSprite.height = self.height*self.scaler

    def setName(self, name): self.name = name
    def getName(self): return self.name
    def isTouched(self, mouseX, mouseY): return False
    def isHidden(self): return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        self.images['DEFAULT'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT'][1])
        self.graphicsSprite.image = self.images['DEFAULT'][0]
    def on_LanguageUpdate(self, newLanguageFont): pass

    def getGroupRequirement(): return 0
#GUIO - 'passiveGraphics_typeA' END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
