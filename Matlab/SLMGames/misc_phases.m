%% setting HW
% Set root object a.k.a. screen to be in pixels unit 
set(0,'units','pixels');

% Set mako camera
[src, vid] = f_get_camera();
src.ExposureTime = 10000; % in microsec
% vid.ROIPosition = [352,406,16,8]; 

triggerconfig(vid,'manual')
start(vid)

% Set SLM
correction=double(imread('F:\SLM-x13138-05\deformation_correction_pattern\CAL_LSH0801946_400nm.bmp')); 
mat_size = size(correction);

slm_fig = figure(100);
f_set_slm_figure(slm_fig); 

camera_fig = figure(30);
axes(camera_fig); % Create axis 

Lambda = 404e-6; % mm = 404nm

%% Actual phase code 
option = 2; 

if option == 1 % mirror phase 
    angle = -pi*5/6; 
    for m = 0:10:100
        x = linspace(0, m*pi, mat_size(2));
        y = linspace(0, m*pi, mat_size(1));
        [X, Y] = meshgrid(x,y); 
        phase = sin(angle)*X + cos(angle)*Y; 

        % phase = 2*pi*rand(size(correction)); % phase mask to apply
        f_put_phase_on_SLM(slm_fig, phase, correction) % applying the mask
        pause(0.5) % Wait for the phase on the SLM to stabilize. 
        img = double(getsnapshot(vid));
        imagesc(camera_fig.CurrentAxes, img); 
    end

elseif option == 2 %% Lense 
    % https://en.wikipedia.org/wiki/Thin_lens#Physical_optics
    % in physical optics the phase a lense gives to a beam is given by
    % exp(2*pi*1j/lambda * r^2/2f) 
    
    pix_to_mm = 12e-3; % 1 pixel of SLM == 12 um == 12e-3 mm
    for f = 1:20:400% mm
        fprintf('f=%d\n', f);

        K = (pi / (Lambda*f)) * pix_to_mm^2;

        rad_amount = min(mat_size)/2.4;
        phase_range = linspace(0, max_phase, rad_amount); 

        phase = zeros(mat_size); 
        origin = [round(mat_size(2)/2) round(mat_size(1)/2)];
        [xx,yy] = meshgrid((1:mat_size(2))-origin(1),(1:mat_size(1))-origin(2)); % create x and y grid. 

        zz = round(sqrt(xx.^2 + yy.^2));
        for radius = 1:2:rad_amount
            phase(zz == radius) = K*radius^2; 
        end
        f_put_phase_on_SLM(slm_fig, phase, correction) % applying the mask
        pause(0.5) % Wait for the phase on the SLM to stabilize. 
        img = double(getsnapshot(vid));
        imagesc(camera_fig.CurrentAxes, img); 

        % figure;
        % imagesc(phase); 
    end
end

%% closing HW
stop(vid)