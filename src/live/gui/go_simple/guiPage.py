from gui.go_base import text_control

import pyglet

#GUIO - 'guiPage' ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class guiPage:
    def __init__(self, windowInstance, systemFunctions, displaySpaceDefiner, guioConfig, imageManager, audioManager, visualManager, pageName, ipcA, path_project):
        #Page Management
        self.windowInstance = windowInstance
        self.displaySpaceDefiner = displaySpaceDefiner
        self.guioConfig = guioConfig
        self.pageName = pageName
        self.imageManager = imageManager
        self.audioManager = audioManager
        self.visualManager = visualManager
        self.ipcA = ipcA
        self.path_project = path_project

        #GUIO Control
        self.batch = pyglet.graphics.Batch()
        self.groups = dict()
        self.GUIOs = dict()
        self.selectedGUIO = None
        self.hoveredGUIO = None
        self.backgroundShape = None
        self.lastMouseInput = None
        self.lastKeyInput   = None

        #Process Control
        self.sysFunctions = systemFunctions
        self.pageAuxillaryFunctions = dict()
        self.pageObjectFunctinos    = dict()
        self.pageLoadFunction    = None
        self.pageEscapeFunction  = None
        self.pageProcessFunction = None
        self.puVar = dict()

    def process(self, t_elapsed_ns):
        for guioName in self.GUIOs.keys(): self.GUIOs[guioName].process(t_elapsed_ns)
        if (self.pageProcessFunction != None): self.pageProcessFunction(self, t_elapsed_ns, onLoad = False)

    def handleMouseEvent(self, event):
        """
        This are the messages that can be seen by GUIOs
        [0]: HOVERENTERED
        [1]: HOVERESCAPED
        [2]: DHOVERENTERED
        [3]: DHOVERESCAPED
        [4]: {'eType': MOVED,    'x': x, 'y': y, 'dx': dx, 'dy': dy}
        [5]: {'eType': PRESSED,  'x': x, 'y': y, 'button': button, 'modifiers': modifiers}
        [6]: {'eType': RELEASED, 'x': x, 'y': y, 'button': button, 'modifiers': modifiers}
        [7]: {'eType': DRAGGED,  'x': x, 'y': y, 'dx': dx, 'dy': dy, 'modifiers': modifiers}
        [8]: {'eType': SCROLLED, 'x': x, 'y': y, 'scroll_x': scroll_x, 'scroll_y': scroll_y}
        """
        if (event['eType'] == "MOVED"): #x, y, dx, dy
            newHovered = self.__findGUIOAtPosition(event['x'], event['y'])
            if (newHovered == self.hoveredGUIO): 
                if (self.hoveredGUIO != None): self.GUIOs[self.hoveredGUIO].handleMouseEvent(event)
            else:
                if (newHovered != None):       self.GUIOs[newHovered].handleMouseEvent({'eType': "HOVERENTERED", 'x': event['x'], 'y': event['y']})
                if (self.hoveredGUIO != None): self.GUIOs[self.hoveredGUIO].handleMouseEvent({'eType': "HOVERESCAPED", 'x': event['x'], 'y': event['y']}) 
                self.hoveredGUIO = newHovered
        elif (event['eType'] == "PRESSED"): #x, y, button, modifiers
            if (self.hoveredGUIO != self.selectedGUIO):
                if (self.selectedGUIO != None): self.GUIOs[self.selectedGUIO].handleMouseEvent({'eType': "SELECTIONESCAPED", 'x': event['x'], 'y': event['y'], 'button': event['button'], 'modifiers': event['modifiers']})
                self.selectedGUIO = self.hoveredGUIO
            if (self.hoveredGUIO != None): self.GUIOs[self.hoveredGUIO].handleMouseEvent(event)
        elif (event['eType'] == "RELEASED"): #x, y, button, modifiers
            if (self.selectedGUIO != None): self.GUIOs[self.selectedGUIO].handleMouseEvent(event)
            if (self.hoveredGUIO != self.selectedGUIO): #If mouse was released after a 'drag', find the object at the mouse release location and send 'HOVERENTERED' and 'HOVERESCAPED' signal to the corresponding objects
                if (self.hoveredGUIO != None):  self.GUIOs[self.hoveredGUIO].handleMouseEvent({'eType': "HOVERENTERED", 'x': event['x'], 'y': event['y']})
                if (self.selectedGUIO != None): self.GUIOs[self.selectedGUIO].handleMouseEvent({'eType': "HOVERESCAPED", 'x': event['x'], 'y': event['y']})
                
        elif (event['eType'] == "DRAGGED"): #x, y, dx, dy, button, modifiers
            newHovered = self.__findGUIOAtPosition(event['x'], event['y'])
            if (self.selectedGUIO != None): self.GUIOs[self.selectedGUIO].handleMouseEvent(event)
            if (newHovered != self.hoveredGUIO):
                if (newHovered != None):       self.GUIOs[newHovered].handleMouseEvent({'eType': "DHOVERENTERED", 'x': event['x'], 'y': event['y'], 'selectedGUIO': self.selectedGUIO})   #To newly hovered object
                if (self.hoveredGUIO != None): self.GUIOs[self.hoveredGUIO].handleMouseEvent({'eType': "DHOVERESCAPED", 'x': event['x'], 'y': event['y']})                                #To previously hovered object
                self.hoveredGUIO = newHovered
            
        elif (event['eType'] == "SCROLLED"): #x, y, scroll_x, scroll_y
            if (self.hoveredGUIO != None): self.GUIOs[self.hoveredGUIO].handleMouseEvent(event)
        self.lastMouseInput = event
        self.visualManager.setLastMouseEvent(event)

    def handleKeyEvent(self, event):
        if ((event['eType'] == 'PRESSED') and (event['symbol'] == 65307)): #ESC
            if (self.selectedGUIO != None): self.GUIOs[self.selectedGUIO].handleKeyEvent({'eType': "SELECTIONESCAPED", 'symbol': event['symbol'], 'modifiers': event['modifiers']}); self.selectedGUIO = None
        else:
            if (self.selectedGUIO != None): self.GUIOs[self.selectedGUIO].handleKeyEvent(event)
        self.lastKeyInput = event

    def draw(self): self.batch.draw()

    def on_PageLoad(self):
        self.lastMouseInput = {'eType': "MOVED", 'x': 0, 'y': 0}
        if (self.selectedGUIO != None): 
            self.GUIOs[self.selectedGUIO].handleMouseEvent({'eType': "HOVERESCAPED", 'x': self.lastMouseInput['x'], 'y': self.lastMouseInput['y']})
            self.GUIOs[self.selectedGUIO].handleMouseEvent({'eType': "SELECTIONESCAPED", 'x': self.lastMouseInput['x'], 'y': self.lastMouseInput['y']})
            self.selectedGUIO = None
        if (self.pageLoadFunction != None): self.pageLoadFunction(self)

    def on_PageEscape(self):
        if (self.pageEscapeFunction != None): self.pageEscapeFunction(self)

    def on_GUIThemeUpdate(self):
        self.backgroundShape.color = self.visualManager.getFromColorTable('PAGEBACKGROUND')
        for guioName in self.GUIOs:
            objectType = type(self.GUIOs[guioName])
            if ((objectType == text_control.textObject_SL) or (objectType == text_control.textObject_SL_I) or (objectType == text_control.textObject_SL_IE)): self.GUIOs[guioName].on_GUIThemeUpdate(newDefaultTextStyle = self.visualManager.getTextStyle('textInputBox_default')['DEFAULT'])
            else:                                                                                                                                                                           self.GUIOs[guioName].on_GUIThemeUpdate()
        
    def on_LanguageUpdate(self):
        for guioName in self.GUIOs: self.GUIOs[guioName].on_LanguageUpdate(newLanguageFont = self.visualManager.getLanguageFont())

    def __findGUIOAtPosition(self, mouseX, mouseY):
        touchedObjects = [_objectName for _objectName in self.GUIOs if ((self.GUIOs[_objectName].isHidden() == False) and (self.GUIOs[_objectName].isTouched(mouseX, mouseY) == True))]
        lastTarget = None
        for objectName in touchedObjects:
            if (lastTarget == None):                                                      lastTarget = objectName
            elif (self.GUIOs[lastTarget].groupOrder < self.GUIOs[objectName].groupOrder): lastTarget = objectName
        return lastTarget
#GUIO - 'guiPage' END -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
