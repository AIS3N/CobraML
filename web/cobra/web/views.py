from django.http import HttpResponse
from django.template import loader
from .forms import *
from .models import *
import numpy as np
from .mlp import trainMLP, predictMLP

def index(request):
    template = loader.get_template('web/index.html')
    form = PlayerStatsForm()
    context = {
        'form': form
    }
    return HttpResponse(template.render(context, request))

def dataset(request):
    template = loader.get_template('web/dataset.html')
    models = ModelX.objects.all()
    weights = Weight.objects.all()
    if request.method == 'POST':
        # create a form instance and populate it with data from the request:
        form = ModelXForm(request.POST)
        # check whether it's valid:
        if form.is_valid():
            print("Saving model")
            name = form.cleaned_data['name']
            layers = form.cleaned_data['layers']
            neurons = form.cleaned_data['neurons']
            dataset = form.cleaned_data['dataset']
            #print(dataset)
            test = trainMLP()
            print(test)
            w = [1, 3, 4, 4]
            #print(w)
            m = ModelX(name=name, layers=layers, neurons=neurons, dataset=dataset)
            m.save()
            for item in w:
                w = Weight(value=item, model=m)
                w.save()

            context = {
                'success': True,
                'form' : ModelXForm(),
                'models' : models,
                'weights' : weights
            }
            return HttpResponse(template.render(context, request))

    # if a GET (or any other method) we'll create a blank form
    else:
        form = ModelXForm()
    context = {
        'form': form,
        'models' : models,
        'weights' : weights
    }
    return HttpResponse(template.render(context, request))

def upload_csv(request):
	data = {}
	if "GET" == request.method:
		return render(request, "web/dataset.html", data)
    # if not GET, then proceed
	try:
		csv_file = request.FILES["csv_file"]
		if not csv_file.name.endswith('.csv'):
			messages.error(request,'File is not CSV type')
			return HttpResponseRedirect(reverse("web:upload_csv"))
        #if file is too large, return
		if csv_file.multiple_chunks():
			messages.error(request,"Uploaded file is too big (%.2f MB)." % (csv_file.size/(1000*1000),))
			return HttpResponseRedirect(reverse("web:upload_csv"))

		file_data = csv_file.read().decode("utf-8")

		lines = file_data.split("\n")
		#loop over the lines and save them in db. If error , store as string and then display
		for line in lines:
			fields = line.split(",")
			data_dict = {}
			data_dict["name"] = fields[0]
			data_dict["start_date_time"] = fields[1]
			data_dict["end_date_time"] = fields[2]
			data_dict["notes"] = fields[3]
			try:
				form = EventsForm(data_dict)
				if form.is_valid():
					form.save()
				else:
					logging.getLogger("error_logger").error(form.errors.as_json())
			except Exception as e:
				logging.getLogger("error_logger").error(repr(e))
				pass

	except Exception as e:
		logging.getLogger("error_logger").error("Unable to upload file. "+repr(e))
		messages.error(request,"Unable to upload file. "+repr(e))

	return HttpResponseRedirect(reverse("web:upload_csv"))
