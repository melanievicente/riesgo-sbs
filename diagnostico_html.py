from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import Select, WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
import time

options = Options()
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")
driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)

url = "https://www.sbs.gob.pe/app/iece/paginas/MostrarResumenClasificaciones.aspx"
driver.get(url)
wait = WebDriverWait(driver, 20)

Select(wait.until(EC.presence_of_element_located((By.NAME, "ctl00$MainContent$DdlPeriodos")))).select_by_value("202601")
time.sleep(1.5)
Select(driver.find_element(By.NAME, "ctl00$MainContent$DdlTiposEntidad")).select_by_value("B")
time.sleep(1.5)
driver.find_element(By.NAME, "ctl00$MainContent$BtnConsultar").click()
time.sleep(2)

celda_entidad = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "td.izquierda")))
tabla_el = celda_entidad.find_element(By.XPATH, "./ancestor::table[1]")

with open("tabla_cruda.html", "w", encoding="utf-8") as f:
    f.write(tabla_el.get_attribute("outerHTML"))

print("Guardado tabla_cruda.html — ábrelo en VS Code")
driver.quit()