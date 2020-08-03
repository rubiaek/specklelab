function [  ] = put_phase_SLM_5(phase,correction,init_fig)
% use init_fig=1 only at the first time to set all figure properties

%% Importing the right correction patterns and setting the right alphas
alpha=215; %for 404, taken from the data sheet @@@
wavelength = 404;         % nm @@@
k = 10^9*2*pi/wavelength; % m

%% Setting screen location
figure(100);
colormap gray(256)
if init_fig
    slm_size = [1024,1280];
    %@@@ coordinates of SLM 'screen' (depends on the desktop configuration)
    % Here SLM screen is on left, and main screen has 1920 pixels 
    scrsz=[1920+5 176 slm_size(2) slm_size(1)]; 
    set(0,'units','pixels');
    set(gcf,'Position',scrsz);
    set(gcf,'menubar','none','toolbar','none')
end
%% Calculating image to send to the SLM (see data sheet for an example)
phase = mod(phase*255/(2*pi)+correction,256);
phase = phase*alpha/255;
img = uint8(phase);
image(img);

%% set clormap and get rid of figure axes
set(gca,'xtick',[],'ytick',[]);
if init_fig
    colormap gray(256)
    axis image
    set(gca,'units','pixels');
    set(gcf,'units','pixels');
    set(gca,'visible','off');
    set(gcf,'Position',scrsz)
    set(gca,'position',[1 1 (scrsz(3)) scrsz(4)]);
end
drawnow;
end
