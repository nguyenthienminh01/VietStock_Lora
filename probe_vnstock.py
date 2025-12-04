import vnstock
import inspect

print("Dir vnstock:", dir(vnstock))
try:
    from vnstock import Vnstock
    print("Vnstock class found")
    print(dir(Vnstock))
except ImportError:
    print("Vnstock class NOT found")

try:
    from vnstock import stock_historical_data
    print("stock_historical_data found")
except ImportError:
    print("stock_historical_data NOT found")
