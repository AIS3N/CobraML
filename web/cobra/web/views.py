from django.http import HttpResponse
from django.template import loader
from .forms import *

def index(request):
    template = loader.get_template('web/index.html')
    form = NameForm()
    context = {
        'form': form
    }
    return HttpResponse(template.render(context, request))
